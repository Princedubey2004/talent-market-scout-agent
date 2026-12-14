"""Market analysis engine for demand, salary, skills, and top employers."""

import logging
import math
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.llm import (
    get_llm,
    has_quota_exhausted,
    invoke_with_retry,
    is_quota_exhausted_error,
)
from app.state import (
    JobPosting,
    MarketInsight,
    SalaryAnalysis,
    SalaryGroup,
    TalentMarketScoutState,
)

logger = logging.getLogger(__name__)

MAX_BATCH_SIZE = 200
MAX_DESCRIPTION_CHARS = 500
RECENT_DAYS_WINDOW = 14
TOP_EMPLOYERS_LIMIT = 10
TOP_SKILLS_LIMIT = 30

# Canonical skill normalization map for merging common variants.
SKILL_ALIASES: dict[str, str] = {
    "react": "React",
    "react.js": "React",
    "reactjs": "React",
    "react js": "React",
    "node": "Node.js",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "python": "Python",
    "py": "Python",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "mysql": "MySQL",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "docker": "Docker",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "artificial intelligence": "AI",
    "ai": "AI",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "sql": "SQL",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "graphql": "GraphQL",
    "rest": "REST APIs",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "git": "Git",
    "terraform": "Terraform",
    "redis": "Redis",
    "kafka": "Kafka",
    "java": "Java",
    "excel": "Excel",
    "microsoft excel": "Excel",
    "ms excel": "Excel",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "tableau": "Tableau",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
}

REVERSE_ALIASES: dict[str, list[str]] = {}
for _alias, _canonical in SKILL_ALIASES.items():
    REVERSE_ALIASES.setdefault(_canonical, []).append(_alias)


class PostingSkillItem(BaseModel):
    """Skills extracted for a single posting within a batch."""

    posting_index: int = Field(..., ge=0)
    skills: list[str] = Field(default_factory=list)


class BatchSkillExtraction(BaseModel):
    """Structured batch output of skills extracted per posting."""

    items: list[PostingSkillItem] = Field(default_factory=list)


SKILL_EXTRACTION_SYSTEM_PROMPT = (
    "You are a technical talent analyst. For each job posting in the batch, "
    "extract only technical and non-technical skills that are explicitly "
    "mentioned in that posting's title or description. Never guess or invent "
    "skills that do not appear in the posting text."
)


def _assign_confidence(
    sample_size: int,
    completeness_ratio: float = 1.0,
    context_label: str = "postings",
) -> tuple[str, str]:
    """Assign high, medium, or low confidence with an explicit reason."""
    if sample_size == 0:
        return (
            "low",
            f"No {context_label} available to support this finding.",
        )
    if sample_size >= 20 and completeness_ratio >= 0.5:
        return (
            "high",
            f"Supported by {sample_size} {context_label} with strong data completeness "
            f"({completeness_ratio:.0%}).",
        )
    if sample_size >= 8 and completeness_ratio >= 0.25:
        return (
            "medium",
            f"Supported by a moderate sample of {sample_size} {context_label} "
            f"({completeness_ratio:.0%} completeness).",
        )
    return (
        "low",
        f"Low sample size ({sample_size} {context_label}; {completeness_ratio:.0%} "
        "completeness), typical of niche roles or low-volume searches.",
    )


def _parse_iso_datetime(raw_value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 date or timestamp string into a UTC-aware datetime."""
    if not isinstance(raw_value, str) or not raw_value.strip():
        return None
    text = raw_value.strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _compute_demand_analysis(
    postings: list[JobPosting],
    now: Optional[datetime] = None,
) -> MarketInsight:
    """Compute demand metrics and recency counts from unique postings."""
    total = len(postings)
    if total == 0:
        conf, reason = _assign_confidence(0, 0.0, "unique postings")
        return MarketInsight(
            summary="No unique job postings were available for demand analysis.",
            key_findings=["0 unique job postings collected."],
            metrics={"total_postings": 0, "recent_postings": 0, "dated_postings": 0},
            top_items=[],
            postings_count=0,
            confidence=conf,
            confidence_reason=reason,
        )

    reference_now = now or datetime.now(timezone.utc)
    cutoff = reference_now - timedelta(days=RECENT_DAYS_WINDOW)

    dated_count = 0
    recent_count = 0
    for posting in postings:
        dt = _parse_iso_datetime(posting.get("created_at"))
        if dt is not None:
            dated_count += 1
            if cutoff <= dt <= reference_now:
                recent_count += 1

    completeness = dated_count / total
    conf, reason = _assign_confidence(
        total,
        completeness_ratio=completeness,
        context_label="unique postings",
    )

    key_findings = [f"Total unique postings analyzed: {total}."]
    if dated_count > 0:
        recent_pct = round((recent_count / dated_count) * 100, 1)
        key_findings.append(
            f"{recent_count} of {dated_count} dated postings ({recent_pct}%) "
            f"were published within the last {RECENT_DAYS_WINDOW} days."
        )
        summary = (
            f"Analyzed {total} unique postings; {recent_count} of {dated_count} "
            f"with timestamps were posted in the last {RECENT_DAYS_WINDOW} days."
        )
    else:
        key_findings.append(
            "Insufficient timestamp data (created_at missing) to assess recency trends."
        )
        summary = (
            f"Analyzed {total} unique postings; timestamp data was unavailable to "
            "determine recency trends."
        )

    return MarketInsight(
        summary=summary,
        key_findings=key_findings,
        metrics={
            "total_postings": total,
            "recent_postings": recent_count,
            "dated_postings": dated_count,
            "recent_window_days": RECENT_DAYS_WINDOW,
        },
        top_items=[],
        postings_count=total,
        confidence=conf,
        confidence_reason=reason,
    )


_HOURLY_PERIOD_RE = re.compile(r"(?:\bper\s+hour\b|\bhourly\b|/(?:hr|hour)\b)")
_MONTHLY_PERIOD_RE = re.compile(r"(?:\bper\s+month\b|\bmonthly\b|/(?:mo|month)\b)")
_YEARLY_PERIOD_RE = re.compile(
    r"(?:\bper\s+year\b|\bper\s+annum\b|\bannually\b|\bannual\b|\byearly\b|"
    r"\blpa\b|\bp\.a\.?(?=\W|$)|/(?:yr|year)\b)"
)


def _detect_salary_period(posting: JobPosting) -> str:
    """Detect pay period only when explicitly and unambiguously indicated in posting text."""
    text = f"{posting.get('title') or ''} {posting.get('description') or ''}".lower()
    matched: list[str] = []
    if _HOURLY_PERIOD_RE.search(text):
        matched.append("hourly")
    if _MONTHLY_PERIOD_RE.search(text):
        matched.append("monthly")
    if _YEARLY_PERIOD_RE.search(text):
        matched.append("yearly")

    if len(matched) == 1:
        return matched[0]
    return "unknown"


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a non-empty sorted list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (pct / 100.0) * (len(sorted_values) - 1)
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return sorted_values[lower]
    fraction = pos - lower
    return sorted_values[lower] + fraction * (sorted_values[upper] - sorted_values[lower])


def _is_valid_salary_bound(value: Any) -> bool:
    """Return True if value is a finite positive number (not bool)."""
    if value is None or isinstance(value, bool):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num) and num > 0


def _build_salary_group(
    currency: Optional[str],
    salary_period: str,
    values: list[float],
) -> SalaryGroup:
    """Compute independent compensation statistics for one (currency, period) group."""
    sorted_vals = sorted(values)
    count = len(sorted_vals)
    return SalaryGroup(
        currency=currency,
        salary_period=salary_period,
        sample_size=count,
        min_salary=round(sorted_vals[0], 2),
        max_salary=round(sorted_vals[-1], 2),
        median_salary=round(_percentile(sorted_vals, 50.0), 2),
        mean_salary=round(sum(sorted_vals) / count, 2),
        p25_salary=round(_percentile(sorted_vals, 25.0), 2),
        p75_salary=round(_percentile(sorted_vals, 75.0), 2),
    )


def _compute_salary_analysis(
    postings: list[JobPosting],
) -> tuple[SalaryAnalysis, list[str]]:
    """Compute compensation percentiles grouped by currency and salary period."""
    total = len(postings)
    notes: list[str] = []
    assumptions: list[str] = []

    if total == 0:
        return (
            SalaryAnalysis(
                currency=None,
                salary_period="unknown",
                sample_size=0,
                min_salary=None,
                max_salary=None,
                median_salary=None,
                mean_salary=None,
                p25_salary=None,
                p75_salary=None,
                salary_groups=[],
                notes=["No postings available for salary analysis."],
            ),
            assumptions,
        )

    grouped_values: dict[tuple[Optional[str], str], list[float]] = {}
    invalid_count = 0
    valid_count = 0

    for posting in postings:
        s_min = posting.get("salary_min")
        s_max = posting.get("salary_max")
        if s_min is None and s_max is None:
            continue

        min_ok = _is_valid_salary_bound(s_min) if s_min is not None else False
        max_ok = _is_valid_salary_bound(s_max) if s_max is not None else False

        if (s_min is not None and not min_ok) or (s_max is not None and not max_ok):
            invalid_count += 1
            continue

        if min_ok and max_ok:
            f_min = float(s_min)  # type: ignore[arg-type]
            f_max = float(s_max)  # type: ignore[arg-type]
            if f_min > f_max:
                invalid_count += 1
                continue
            representative = (f_min + f_max) / 2.0
        elif min_ok:
            representative = float(s_min)  # type: ignore[arg-type]
        else:
            representative = float(s_max)  # type: ignore[arg-type]

        period = _detect_salary_period(posting)
        raw_currency = posting.get("salary_currency")
        currency = (
            raw_currency.strip()
            if isinstance(raw_currency, str) and raw_currency.strip()
            else None
        )
        grouped_values.setdefault((currency, period), []).append(representative)
        valid_count += 1

    if invalid_count > 0:
        notes.append(
            f"Excluded {invalid_count} posting(s) with invalid or inconsistent salary values."
        )

    if valid_count == 0:
        notes.append("No valid salary data disclosed in the collected postings.")
        return (
            SalaryAnalysis(
                currency=None,
                salary_period="unknown",
                sample_size=0,
                min_salary=None,
                max_salary=None,
                median_salary=None,
                mean_salary=None,
                p25_salary=None,
                p75_salary=None,
                salary_groups=[],
                notes=notes,
            ),
            assumptions,
        )

    salary_groups = [
        _build_salary_group(currency, period, vals)
        for (currency, period), vals in grouped_values.items()
    ]
    salary_groups.sort(
        key=lambda grp: (-grp["sample_size"], grp.get("currency") or "", grp["salary_period"])
    )

    primary = salary_groups[0]
    disclosure_pct = round((valid_count / total) * 100.0, 2)
    notes.append(f"Salary disclosure rate: {disclosure_pct}% ({valid_count}/{total} postings).")

    if len(salary_groups) > 1:
        notes.append(
            f"Grouped salaries into {len(salary_groups)} independent currency/period "
            "distributions without currency conversion or period mixing; primary fields "
            "reflect the largest group."
        )

    if any(grp.get("currency") for grp in salary_groups):
        assumptions.append(
            "Salary currency may be inferred from the Adzuna country code and is not "
            "independently verified per posting."
        )
    if any(grp["salary_period"] == "unknown" for grp in salary_groups):
        assumptions.append(
            "Salary figures with unknown pay periods were grouped separately and reported "
            "as disclosed without annualization."
        )

    return (
        SalaryAnalysis(
            currency=primary.get("currency"),
            salary_period=primary["salary_period"],
            sample_size=primary["sample_size"],
            min_salary=primary["min_salary"],
            max_salary=primary["max_salary"],
            median_salary=primary["median_salary"],
            mean_salary=primary["mean_salary"],
            p25_salary=primary["p25_salary"],
            p75_salary=primary["p75_salary"],
            salary_groups=salary_groups,
            notes=notes,
        ),
        assumptions,
    )


def _normalize_skill(raw_skill: str) -> str:
    """Merge common skill variants into canonical names."""
    cleaned = raw_skill.strip()
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in SKILL_ALIASES:
        return SKILL_ALIASES[lowered]
    return cleaned


def _has_evidence_in_posting(raw_skill: str, canonical: str, posting_text_lower: str) -> bool:
    """Verify that the skill or one of its known aliases appears in the posting text.

    Uses boundary-safe matching so short tokens (e.g., `Java`) do not match
    substrings inside distinct skills (e.g., `JavaScript`), while supporting
    multi-word skill phrases and symbols (e.g., `Machine Learning`, `Node.js`).
    """
    if not posting_text_lower:
        return False
    candidates = {raw_skill.strip().lower(), canonical.lower()}
    for alias in REVERSE_ALIASES.get(canonical, []):
        candidates.add(alias.lower())

    for cand in candidates:
        if not cand:
            continue
        pattern = rf"(?<![a-z0-9_]){re.escape(cand)}(?![a-z0-9_])"
        if re.search(pattern, posting_text_lower):
            return True
    return False


def _extract_skills_deterministically(posting_text_lower: str) -> list[str]:
    """Extract verified canonical skills from posting text using alias matching."""
    if not posting_text_lower:
        return []
    found: list[str] = []
    seen_canonical: set[str] = set()
    for alias, canonical in SKILL_ALIASES.items():
        if canonical in seen_canonical:
            continue
        pattern = rf"(?<![a-z0-9_]){re.escape(alias)}(?![a-z0-9_])"
        if re.search(pattern, posting_text_lower):
            seen_canonical.add(canonical)
            found.append(canonical)
    return found


def _compute_skills_analysis(
    postings: list[JobPosting],
    quota_already_exhausted: bool = False,
) -> tuple[MarketInsight, list[str], list[str]]:
    """Extract and aggregate skills across batches of up to 200 postings."""
    total = len(postings)
    run_notes: list[str] = []
    errors: list[str] = []

    if total == 0:
        conf, reason = _assign_confidence(0, 0.0, "postings")
        return (
            MarketInsight(
                summary="No postings available for skills extraction.",
                key_findings=[],
                metrics={"total_postings": 0, "postings_with_skills": 0},
                top_items=[],
                postings_count=0,
                confidence=conf,
                confidence_reason=reason,
            ),
            run_notes,
            errors,
        )

    skill_counts: Counter[str] = Counter()
    postings_with_skills = 0
    num_batches = math.ceil(total / MAX_BATCH_SIZE)
    llm_succeeded_any_batch = False
    used_deterministic_fallback = False

    for batch_idx in range(num_batches):
        start = batch_idx * MAX_BATCH_SIZE
        batch = postings[start : start + MAX_BATCH_SIZE]

        batch_payload = []
        for idx, posting in enumerate(batch):
            title = (posting.get("title") or "").strip()
            desc = (posting.get("description") or "").strip()[:MAX_DESCRIPTION_CHARS]
            batch_payload.append({"posting_index": idx, "title": title, "description": desc})

        extracted_map: dict[int, list[str]] = {}
        batch_used_fallback = False
        if quota_already_exhausted:
            batch_used_fallback = True
            used_deterministic_fallback = True
            if batch_idx == 0:
                run_notes.append(
                    "Skills extraction skipped Gemini (quota exhausted); "
                    "used deterministic keyword/alias matching."
                )
        else:
            try:
                llm = get_llm()
                structured_llm = llm.with_structured_output(BatchSkillExtraction)
                prompt_lines = [
                    f"[{item['posting_index']}] Title: {item['title']} | Description: {item['description']}"
                    for item in batch_payload
                ]
                result = invoke_with_retry(
                    structured_llm,
                    [
                        ("system", SKILL_EXTRACTION_SYSTEM_PROMPT),
                        ("human", "\n".join(prompt_lines)),
                    ],
                )
                if isinstance(result, BatchSkillExtraction):
                    llm_succeeded_any_batch = True
                    for entry in result.items:
                        extracted_map[entry.posting_index] = list(entry.skills or [])
                else:
                    batch_used_fallback = True
                    used_deterministic_fallback = True
            except Exception as exc:
                batch_used_fallback = True
                used_deterministic_fallback = True
                if is_quota_exhausted_error(exc):
                    quota_already_exhausted = True
                    safe_err = (
                        f"Skills extraction LLM error (quota exhausted: {type(exc).__name__}) "
                        f"in batch {batch_idx + 1}/{num_batches}; used deterministic fallback."
                    )
                else:
                    safe_err = (
                        f"Skills extraction LLM error in batch {batch_idx + 1}/{num_batches} "
                        f"({type(exc).__name__}); used deterministic fallback."
                    )
                logger.warning(safe_err)
                errors.append(safe_err)

        for idx, posting in enumerate(batch):
            posting_text = (
                f"{posting.get('title') or ''} {posting.get('description') or ''}"
            ).lower()
            raw_skills = list(posting.get("skills") or [])
            if batch_used_fallback:
                raw_skills.extend(_extract_skills_deterministically(posting_text))
            else:
                raw_skills.extend(extracted_map.get(idx, []))

            seen_for_posting: set[str] = set()
            for raw_skill in raw_skills:
                if not isinstance(raw_skill, str) or not raw_skill.strip():
                    continue
                canonical = _normalize_skill(raw_skill)
                if not canonical or canonical in seen_for_posting:
                    continue
                if _has_evidence_in_posting(raw_skill, canonical, posting_text):
                    seen_for_posting.add(canonical)

            if seen_for_posting:
                postings_with_skills += 1
                for skill in seen_for_posting:
                    skill_counts[skill] += 1

    run_notes.append(
        f"Processed {total} posting(s) for skills across {num_batches} batch(es) "
        f"(max {MAX_BATCH_SIZE}/batch)."
    )

    top_items = [
        {
            "skill": skill,
            "count": count,
            "percentage": round((count / total) * 100.0, 1),
        }
        for skill, count in skill_counts.most_common(TOP_SKILLS_LIMIT)
    ]

    completeness = postings_with_skills / total
    if used_deterministic_fallback and not llm_succeeded_any_batch:
        conf = "low"
        reason = (
            f"Deterministic keyword/alias matching only across {postings_with_skills} "
            "posting(s) (Gemini unavailable or quota exhausted); confidence kept low."
        )
    else:
        conf, reason = _assign_confidence(
            postings_with_skills,
            completeness_ratio=completeness,
            context_label="postings with extracted skills",
        )

    if top_items:
        top_names = ", ".join(item["skill"] for item in top_items[:5])
        summary = f"Top in-demand skills across {total} postings: {top_names}."
        key_findings = [
            f"{item['skill']}: {item['count']} postings ({item['percentage']}%)"
            for item in top_items[:5]
        ]
    else:
        summary = f"No verified skills were extracted from {total} postings."
        key_findings = []

    return (
        MarketInsight(
            summary=summary,
            key_findings=key_findings,
            metrics={
                "total_postings": total,
                "postings_with_skills": postings_with_skills,
                "unique_skills_count": len(skill_counts),
            },
            top_items=top_items,
            postings_count=postings_with_skills,
            confidence=conf,
            confidence_reason=reason,
        ),
        run_notes,
        errors,
    )


def _compute_top_employers(
    postings: list[JobPosting],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Aggregate posting counts per employer, handling missing company names safely."""
    total = len(postings)
    if total == 0:
        return [], []

    counts: Counter[str] = Counter()
    missing_company_count = 0

    for posting in postings:
        company = posting.get("company")
        if isinstance(company, str) and company.strip():
            counts[company.strip()] += 1
        else:
            missing_company_count += 1

    top_employers = [
        {
            "company": name,
            "postings_count": count,
            "percentage": round((count / total) * 100.0, 1),
        }
        for name, count in counts.most_common(TOP_EMPLOYERS_LIMIT)
    ]

    notes: list[str] = []
    if missing_company_count > 0:
        notes.append(
            f"{missing_company_count} posting(s) had missing company names and were "
            "excluded from top employers."
        )

    return top_employers, notes


def analysis_node(state: TalentMarketScoutState) -> dict[str, Any]:
    """Run demand, salary, skills, and top-employer analysis on fetched postings.

    Processes postings in batches of at most 200, preserves original postings
    and existing state data, and records assumptions, run notes, and safe errors.

    Args:
        state: Current `TalentMarketScoutState` dictionary.

    Returns:
        Partial state update populating `demand_analysis`, `salary_analysis`,
        `skills_analysis`, `top_employers`, `assumptions`, `run_notes`, and `errors`.
    """
    postings = list(state.get("unique_postings") or state.get("postings") or [])

    run_notes = list(state.get("run_notes") or [])
    assumptions = list(state.get("assumptions") or [])
    errors = list(state.get("errors") or [])

    demand_analysis = _compute_demand_analysis(postings)
    salary_analysis, salary_assumptions = _compute_salary_analysis(postings)
    skills_analysis, skill_notes, skill_errors = _compute_skills_analysis(
        postings,
        quota_already_exhausted=has_quota_exhausted(errors),
    )
    top_employers, employer_notes = _compute_top_employers(postings)

    for note in salary_assumptions:
        if note not in assumptions:
            assumptions.append(note)

    run_notes.extend(skill_notes)
    run_notes.extend(employer_notes)
    run_notes.append(f"Analysis node completed on {len(postings)} unique posting(s).")
    errors.extend(skill_errors)

    return {
        "demand_analysis": demand_analysis,
        "salary_analysis": salary_analysis,
        "skills_analysis": skills_analysis,
        "top_employers": top_employers,
        "assumptions": assumptions,
        "run_notes": run_notes,
        "errors": errors,
    }
