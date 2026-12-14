"""Job fetching node integrating the Adzuna Jobs API tool."""

import re
from typing import Any, Optional

from app.config import get_config_value

from app.llm import (
    get_llm_with_tools,
    has_quota_exhausted,
    invoke_with_retry,
    is_quota_exhausted_error,
)
from app.state import JobPosting, TalentMarketScoutState
from app.tools.adzuna import MAX_RESULTS_PER_PAGE, fetch_adzuna_jobs, search_adzuna_jobs

MAX_FETCH_RETRIES = 2
DEFAULT_TARGET_POSTINGS = 20
DEFAULT_COUNTRY = "in"

SENIORITY_PREFIXES = (
    "senior",
    "sr.",
    "sr",
    "junior",
    "jr.",
    "jr",
    "lead",
    "principal",
    "staff",
    "associate",
    "entry level",
    "entry-level",
)

# Ordered country keyword rules using word-boundary matching to avoid
# false positives (e.g., "in" inside "Austin").
COUNTRY_LOCATION_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    (
        "in",
        (
            "india",
            "bengaluru",
            "bangalore",
            "mumbai",
            "delhi",
            "new delhi",
            "hyderabad",
            "pune",
            "chennai",
            "kolkata",
            "noida",
            "gurugram",
            "gurgaon",
            "ahmedabad",
            "kochi",
            "jaipur",
            "chandigarh",
            "karnataka",
            "maharashtra",
            "tamil nadu",
            "telangana",
        ),
    ),
    (
        "us",
        (
            "united states",
            "usa",
            "u.s.a",
            "u.s",
            "texas",
            "california",
            "new york",
            "seattle",
            "austin",
            "san francisco",
            "chicago",
            "boston",
            "atlanta",
            "denver",
            "florida",
            "illinois",
            "massachusetts",
            "washington",
            "dallas",
            "houston",
            "los angeles",
            "tx",
            "ny",
            "wa",
            "fl",
        ),
    ),
    (
        "gb",
        (
            "united kingdom",
            "uk",
            "u.k",
            "england",
            "scotland",
            "wales",
            "london",
            "manchester",
            "birmingham",
            "edinburgh",
            "bristol",
        ),
    ),
    (
        "ca",
        (
            "canada",
            "toronto",
            "vancouver",
            "montreal",
            "ottawa",
            "calgary",
            "ontario",
            "quebec",
            "british columbia",
        ),
    ),
    (
        "au",
        (
            "australia",
            "sydney",
            "melbourne",
            "brisbane",
            "perth",
            "adelaide",
        ),
    ),
    ("sg", ("singapore",)),
    ("de", ("germany", "deutschland", "berlin", "munich", "frankfurt", "hamburg")),
    ("fr", ("france", "paris", "lyon")),
    ("nl", ("netherlands", "amsterdam", "rotterdam")),
]


def resolve_country_from_location(
    location: Optional[str],
) -> tuple[str, Optional[str]]:
    """Determine the Adzuna country code from a requested location string.

    Falls back to `ADZUNA_COUNTRY` (or `"in"`) when no country or known
    region/city matches, returning an explicit assumption note when falling back.
    """
    loc_text = (location or "").strip().lower()
    if loc_text:
        for country_code, keywords in COUNTRY_LOCATION_KEYWORDS:
            for keyword in keywords:
                if re.search(rf"\b{re.escape(keyword)}\b", loc_text):
                    return country_code, None

    env_country = (get_config_value("ADZUNA_COUNTRY", DEFAULT_COUNTRY) or DEFAULT_COUNTRY).strip().lower()
    fallback_country = (
        env_country if len(env_country) == 2 and env_country.isalpha() else DEFAULT_COUNTRY
    )
    if loc_text:
        assumption = (
            f"Location '{location}' did not match a specific country rule; "
            f"defaulted Adzuna country to '{fallback_country}'."
        )
    else:
        assumption = (
            f"No search location specified; defaulted Adzuna country to '{fallback_country}'."
        )
    return fallback_country, assumption


def _posting_dedup_key(posting: JobPosting) -> tuple[Any, ...]:
    """Build a deduplication key prioritizing `job_id` with a safe fallback."""
    job_id = str(posting.get("job_id") or "").strip()
    if job_id:
        return ("id", job_id)
    return (
        "fallback",
        str(posting.get("title") or "").strip().lower(),
        str(posting.get("company") or "").strip().lower(),
        str(posting.get("location") or "").strip().lower(),
        str(posting.get("url") or "").strip().lower(),
    )


def _deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Combine postings while preserving order and removing duplicates."""
    seen: set[tuple[Any, ...]] = set()
    unique: list[JobPosting] = []
    for posting in postings:
        key = _posting_dedup_key(posting)
        if key not in seen:
            seen.add(key)
            unique.append(posting)
    return unique


def _strip_seniority_prefix(title: str) -> str:
    """Remove a leading seniority keyword to broaden a job title query."""
    lowered = title.strip().lower()
    for prefix in SENIORITY_PREFIXES:
        if lowered.startswith(f"{prefix} "):
            stripped = title.strip()[len(prefix) :].strip(" -–—")
            if stripped:
                return stripped
    return title.strip()


def _build_queries_for_attempt(
    base_titles: list[str],
    search_location: Optional[str],
    attempt_number: int,
) -> list[tuple[str, Optional[str], int]]:
    """Build `(title, location, page)` tuples for the current fetch attempt.

    Attempt 1 queries each planned title at page 1.
    Attempt 2 (retry) broadens the query by stripping seniority prefixes,
    relaxing multi-part locations to the broader region if applicable, or
    advancing to page 2 while avoiding duplicate requests.
    """
    if attempt_number <= 1:
        return [(title, search_location, 1) for title in base_titles]

    queries: list[tuple[str, Optional[str], int]] = []
    seen_queries: set[tuple[str, str, int]] = set()

    def _add(title_val: str, loc_val: Optional[str], page_val: int) -> None:
        key = (title_val.strip().lower(), (loc_val or "").strip().lower(), page_val)
        if title_val.strip() and key not in seen_queries:
            seen_queries.add(key)
            queries.append((title_val.strip(), loc_val, page_val))

    for title in base_titles:
        broadened = _strip_seniority_prefix(title)
        if broadened.lower() != title.strip().lower():
            _add(broadened, search_location, 1)

    if search_location and "," in search_location:
        broader_loc = search_location.split(",")[-1].strip() or None
        if broader_loc and broader_loc.lower() != search_location.strip().lower():
            for title in base_titles:
                _add(title, broader_loc, 1)

    for title in base_titles:
        _add(title, search_location, 2)

    return queries


def _plan_tool_calls_with_llm(
    queries: list[tuple[str, Optional[str], int]],
    results_per_page: int,
    country: str,
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Ask the tool-bound Gemini LLM to emit `search_adzuna_jobs` tool calls.

    Returns `(planned_calls, error_note)`. Never exposes API credentials.
    """
    try:
        llm_with_tools = get_llm_with_tools()
        query_lines = [
            f"- role={title!r}, location={loc!r}, results_per_page={results_per_page}, "
            f"page={page_num}, country={country!r}"
            for title, loc, page_num in queries
        ]
        prompt = (
            "Call `search_adzuna_jobs` for each of the following planned job searches. "
            "Use the exact parameters provided without inventing locations or roles:\n"
            + "\n".join(query_lines)
        )
        ai_msg = invoke_with_retry(
            llm_with_tools,
            [
                (
                    "system",
                    "You are a job-search tool caller. Invoke search_adzuna_jobs "
                    "for the requested queries.",
                ),
                ("human", prompt),
            ],
        )
    except Exception as exc:
        if is_quota_exhausted_error(exc):
            return [], f"Tool-calling LLM skipped (quota exhausted: {type(exc).__name__}); using direct Adzuna fallback."
        return [], f"Tool-calling LLM unavailable ({type(exc).__name__}); using direct Adzuna fallback."

    raw_tool_calls = getattr(ai_msg, "tool_calls", None)
    if not isinstance(raw_tool_calls, list) or not raw_tool_calls:
        return [], "LLM returned no tool calls; using direct Adzuna fallback."

    valid_calls: list[dict[str, Any]] = []
    for call in raw_tool_calls:
        if not isinstance(call, dict):
            continue
        if call.get("name") != "search_adzuna_jobs":
            continue
        args = call.get("args")
        if not isinstance(args, dict):
            continue
        role_arg = str(args.get("role") or "").strip()
        if not role_arg:
            continue
        valid_calls.append(
            {
                "role": role_arg,
                "location": args.get("location"),
                "results_per_page": args.get("results_per_page", results_per_page),
                "page": args.get("page", 1),
                "country": args.get("country") or country,
            }
        )

    if not valid_calls:
        return [], "LLM returned malformed tool calls; using direct Adzuna fallback."

    return valid_calls, None


def fetching_node(state: TalentMarketScoutState) -> dict[str, Any]:
    """Fetch real job postings from Adzuna using the planned search queries.

    Respects `MAX_FETCH_RETRIES = 2`, deduplicates postings across title
    variants, preserves previously fetched valid postings on API errors,
    and never fabricates job data.

    Args:
        state: Current `TalentMarketScoutState` dictionary.

    Returns:
        Partial state update with `postings`, `unique_postings`,
        `total_fetched`, `retry_count`, `search_complete`, `run_notes`,
        `assumptions`, and `errors`.
    """
    existing_postings = list(state.get("postings") or [])
    existing_unique = list(state.get("unique_postings") or existing_postings)
    current_retries = state.get("retry_count", 0)
    retry_count = min(current_retries + 1, MAX_FETCH_RETRIES)
    target_postings = state.get("target_postings") or DEFAULT_TARGET_POSTINGS

    raw_titles = list(state.get("search_titles") or [])
    if not raw_titles and state.get("role"):
        raw_titles = [str(state["role"]).strip()]
    base_titles = [t.strip() for t in raw_titles if isinstance(t, str) and t.strip()]

    search_location = state.get("search_location") or state.get("location")
    country, country_assumption = resolve_country_from_location(search_location)

    run_notes = list(state.get("run_notes") or [])
    assumptions = list(state.get("assumptions") or [])
    errors = list(state.get("errors") or [])

    if country_assumption and country_assumption not in assumptions:
        assumptions.append(country_assumption)

    if not base_titles:
        run_notes.append(
            f"Fetching attempt {retry_count}/{MAX_FETCH_RETRIES} skipped: no search titles."
        )
        return {
            "postings": existing_postings,
            "unique_postings": existing_unique,
            "total_fetched": len(existing_postings),
            "retry_count": retry_count,
            "search_complete": False,
            "run_notes": run_notes,
            "assumptions": assumptions,
            "errors": errors,
        }

    results_per_page = max(1, min(int(target_postings), MAX_RESULTS_PER_PAGE))
    queries = _build_queries_for_attempt(base_titles, search_location, retry_count)

    combined_postings = list(existing_postings)
    unique_postings = _deduplicate_postings(existing_unique)
    executed_queries: set[tuple[str, str, int]] = set()
    had_api_error = False
    new_postings_count = 0

    if retry_count > 1:
        tool_calls = []
        tool_plan_note = (
            f"Fetching retry {retry_count}/{MAX_FETCH_RETRIES}: skipped Gemini tool "
            "re-planning to conserve quota."
        )
    elif has_quota_exhausted(errors):
        tool_calls = []
        tool_plan_note = "Fetching skipped Gemini tool planning (quota exhausted)."
    else:
        tool_calls, tool_plan_note = _plan_tool_calls_with_llm(
            queries=queries,
            results_per_page=results_per_page,
            country=country,
        )
    used_llm_tool_calls = bool(tool_calls)
    if tool_plan_note:
        run_notes.append(tool_plan_note)

    call_specs = (
        tool_calls
        if used_llm_tool_calls
        else [
            {
                "role": title_query,
                "location": loc_query,
                "results_per_page": results_per_page,
                "page": page_num,
                "country": country,
            }
            for title_query, loc_query, page_num in queries
        ]
    )

    for call_args in call_specs:
        if len(unique_postings) >= target_postings:
            break

        title_query = str(call_args.get("role") or "").strip()
        loc_query = call_args.get("location")
        try:
            page_num = max(1, int(call_args.get("page") or 1))
        except (TypeError, ValueError):
            page_num = 1
        try:
            rpp = max(1, min(int(call_args.get("results_per_page") or results_per_page), MAX_RESULTS_PER_PAGE))
        except (TypeError, ValueError):
            rpp = results_per_page
        call_country = str(call_args.get("country") or country).strip().lower()

        query_key = (
            title_query.lower(),
            (str(loc_query) if loc_query is not None else "").strip().lower(),
            page_num,
        )
        if not title_query or query_key in executed_queries:
            continue
        executed_queries.add(query_key)

        try:
            if used_llm_tool_calls:
                response = search_adzuna_jobs.invoke(
                    {
                        "role": title_query,
                        "location": loc_query,
                        "results_per_page": rpp,
                        "page": page_num,
                        "country": call_country,
                    }
                )
            else:
                response = fetch_adzuna_jobs(
                    role=title_query,
                    location=loc_query,
                    results_per_page=rpp,
                    page=page_num,
                    country=call_country,
                )
        except Exception as exc:
            had_api_error = True
            errors.append(f"Adzuna tool execution error ({type(exc).__name__}).")
            continue

        if not isinstance(response, dict) or response.get("status") != "ok":
            had_api_error = True
            err_msg = (
                response.get("error")
                if isinstance(response, dict)
                else "Adzuna API request failed."
            ) or "Adzuna API request failed."
            errors.append(str(err_msg))
            if "429" in str(err_msg):
                break
            continue

        fetched_batch = list(response.get("postings") or [])
        if fetched_batch:
            combined_postings.extend(fetched_batch)
            new_postings_count += len(fetched_batch)
            unique_postings = _deduplicate_postings(combined_postings)

    if had_api_error and len(unique_postings) == 0:
        search_complete = False
    else:
        search_complete = len(unique_postings) >= target_postings

    run_notes.append(
        f"Fetching attempt {retry_count}/{MAX_FETCH_RETRIES} (country={country}): "
        f"queried {len(executed_queries)} search(es), fetched {new_postings_count} "
        f"new posting(s), {len(unique_postings)} unique total."
    )

    return {
        "postings": combined_postings,
        "unique_postings": unique_postings,
        "total_fetched": len(combined_postings),
        "retry_count": retry_count,
        "search_complete": search_complete,
        "run_notes": run_notes,
        "assumptions": assumptions,
        "errors": errors,
    }
