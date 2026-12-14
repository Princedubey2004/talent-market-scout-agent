"""Adzuna Jobs API integration and LangChain tool."""

import logging
import os
from typing import Any, Optional

import httpx
from dotenv import load_dotenv
from langchain.tools import tool

from app.state import JobPosting

logger = logging.getLogger(__name__)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_RESULTS_PER_PAGE = 20
MAX_RESULTS_PER_PAGE = 50
DEFAULT_COUNTRY = "in"

# Note: Adzuna search responses do not include a per-posting currency field.
# Currency is inferred from the Adzuna country code, not independently verified
# per posting.
COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}


def _infer_work_mode(title: str, description: Optional[str]) -> Optional[str]:
    """Infer work mode only when explicitly stated in posting text."""
    text = f"{title} {description or ''}".lower()
    if "hybrid" in text:
        return "hybrid"
    if "remote" in text or "work from home" in text or "wfh" in text:
        return "remote"
    if "onsite" in text or "on-site" in text or "in-office" in text:
        return "onsite"
    return None


def _parse_float(value: Any) -> Optional[float]:
    """Safely convert numeric salary values to float."""
    if value is None:
        return None
    try:
        parsed = float(value)
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None


def parse_adzuna_posting(raw_item: dict[str, Any], country: str) -> JobPosting:
    """Normalize a single Adzuna job result into a `JobPosting` TypedDict.

    Missing fields are left as `None` (or empty list for `skills`) without
    fabricating any job information. Note that `salary_currency` is inferred
    from the Adzuna `country` code when salary bounds are present, and is not
    independently verified per posting.
    """
    title = str(raw_item.get("title") or "").strip()

    company_raw = raw_item.get("company")
    company: Optional[str] = None
    if isinstance(company_raw, dict):
        name = company_raw.get("display_name")
        company = str(name).strip() if name else None

    location_raw = raw_item.get("location")
    location: Optional[str] = None
    if isinstance(location_raw, dict):
        loc_name = location_raw.get("display_name")
        location = str(loc_name).strip() if loc_name else None

    description_raw = raw_item.get("description")
    description = str(description_raw).strip() if description_raw else None

    salary_min = _parse_float(raw_item.get("salary_min"))
    salary_max = _parse_float(raw_item.get("salary_max"))
    salary_currency = (
        COUNTRY_CURRENCY_MAP.get(country.lower())
        if (salary_min is not None or salary_max is not None)
        else None
    )

    created_raw = raw_item.get("created")
    created_at = str(created_raw).strip() if created_raw else None

    url_raw = raw_item.get("redirect_url")
    url = str(url_raw).strip() if url_raw else None

    job_id_raw = raw_item.get("id")
    job_id = str(job_id_raw).strip() if job_id_raw is not None else ""

    return JobPosting(
        job_id=job_id,
        title=title,
        company=company,
        location=location,
        work_mode=_infer_work_mode(title, description),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency=salary_currency,
        created_at=created_at,
        description=description,
        skills=[],
        url=url,
    )


def _error_response(
    error: str,
    page: int = 1,
    results_per_page: int = DEFAULT_RESULTS_PER_PAGE,
    country: str = DEFAULT_COUNTRY,
) -> dict[str, Any]:
    """Build a consistent structured error payload without exposing secrets."""
    return {
        "status": "error",
        "postings": [],
        "total_results": 0,
        "page": page,
        "results_per_page": results_per_page,
        "country": country,
        "error": error,
    }


def _parse_positive_int(value: Any, field_name: str) -> tuple[Optional[int], Optional[str]]:
    """Validate and convert an input to a positive integer (>= 1)."""
    if isinstance(value, bool):
        return None, f"{field_name} must be a positive integer."
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None, f"{field_name} must be a positive integer."
    if parsed < 1:
        return None, f"{field_name} must be at least 1."
    return parsed, None


def _parse_positive_float(value: Any, field_name: str) -> tuple[Optional[float], Optional[str]]:
    """Validate and convert an input to a positive float (> 0)."""
    if isinstance(value, bool):
        return None, f"{field_name} must be a positive number."
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None, f"{field_name} must be a positive number."
    if parsed <= 0:
        return None, f"{field_name} must be greater than 0."
    return parsed, None


def _safe_parse_count(raw_count: Any, fallback: int) -> int:
    """Safely convert Adzuna `count` to a non-negative integer."""
    if raw_count is None or isinstance(raw_count, bool):
        return fallback
    try:
        parsed = int(raw_count)
        return parsed if parsed >= 0 else fallback
    except (TypeError, ValueError):
        return fallback


def fetch_adzuna_jobs(
    role: str,
    location: Optional[str] = None,
    results_per_page: int = DEFAULT_RESULTS_PER_PAGE,
    page: int = 1,
    country: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Query the Adzuna Jobs API and return normalized `JobPosting` records.

    Loads `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, and `ADZUNA_COUNTRY` from `.env`
    or environment variables. Never exposes API credentials or full request URLs
    in logs or error messages.
    """
    load_dotenv()

    raw_country = country if country is not None else (os.getenv("ADZUNA_COUNTRY") or DEFAULT_COUNTRY)
    if not isinstance(raw_country, str) or not raw_country.strip():
        return _error_response("Country code must be a non-empty 2-letter ISO code.")
    resolved_country = raw_country.strip().lower()
    if len(resolved_country) != 2 or not resolved_country.isalpha():
        return _error_response(
            "Country code must be a valid 2-letter alphabetic code.",
            country=DEFAULT_COUNTRY,
        )

    resolved_page, page_err = _parse_positive_int(page, "page")
    if page_err or resolved_page is None:
        return _error_response(page_err or "Invalid page.", country=resolved_country)

    resolved_rpp, rpp_err = _parse_positive_int(results_per_page, "results_per_page")
    if rpp_err or resolved_rpp is None:
        return _error_response(
            rpp_err or "Invalid results_per_page.",
            page=resolved_page,
            country=resolved_country,
        )
    resolved_rpp = min(resolved_rpp, MAX_RESULTS_PER_PAGE)

    resolved_timeout, timeout_err = _parse_positive_float(timeout, "timeout")
    if timeout_err or resolved_timeout is None:
        return _error_response(
            timeout_err or "Invalid timeout.",
            page=resolved_page,
            results_per_page=resolved_rpp,
            country=resolved_country,
        )

    if not isinstance(role, str) or not role.strip():
        return _error_response(
            "Role / job title must not be empty.",
            page=resolved_page,
            results_per_page=resolved_rpp,
            country=resolved_country,
        )
    role_query = role.strip()

    app_id = (os.getenv("ADZUNA_APP_ID") or "").strip()
    app_key = (os.getenv("ADZUNA_APP_KEY") or "").strip()
    if not app_id or not app_key:
        logger.error("Adzuna credentials are missing from environment.")
        return _error_response(
            "Missing Adzuna API credentials (ADZUNA_APP_ID / ADZUNA_APP_KEY).",
            page=resolved_page,
            results_per_page=resolved_rpp,
            country=resolved_country,
        )

    endpoint = f"{ADZUNA_BASE_URL}/{resolved_country}/search/{resolved_page}"
    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": resolved_rpp,
        "what": role_query,
    }
    if isinstance(location, str) and location.strip():
        params["where"] = location.strip()

    try:
        with httpx.Client(timeout=resolved_timeout) as client:
            response = client.get(
                endpoint,
                params=params,
                headers={"Accept": "application/json"},
            )
            response.raise_for_status()
            payload = response.json()
    except httpx.TimeoutException:
        logger.warning("Adzuna API request timed out.")
        return _error_response(
            "Adzuna API request timed out.",
            page=resolved_page,
            results_per_page=resolved_rpp,
            country=resolved_country,
        )
    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code
        if status_code in (401, 403):
            err_msg = f"Adzuna API authentication failed (HTTP {status_code})."
        elif status_code == 429:
            err_msg = "Adzuna API rate limit exceeded (HTTP 429)."
        else:
            err_msg = f"Adzuna API returned HTTP {status_code}."
        logger.warning(err_msg)
        return _error_response(
            err_msg,
            page=resolved_page,
            results_per_page=resolved_rpp,
            country=resolved_country,
        )
    except httpx.RequestError as exc:
        logger.warning("Adzuna API network error: %s", type(exc).__name__)
        return _error_response(
            f"Network error while contacting Adzuna API ({type(exc).__name__}).",
            page=resolved_page,
            results_per_page=resolved_rpp,
            country=resolved_country,
        )
    except ValueError:
        logger.warning("Adzuna API returned invalid JSON.")
        return _error_response(
            "Invalid JSON response received from Adzuna API.",
            page=resolved_page,
            results_per_page=resolved_rpp,
            country=resolved_country,
        )

    if not isinstance(payload, dict):
        logger.warning("Adzuna API returned unexpected JSON root type: %s", type(payload).__name__)
        return _error_response(
            "Malformed response from Adzuna API: expected JSON object.",
            page=resolved_page,
            results_per_page=resolved_rpp,
            country=resolved_country,
        )

    raw_results = payload.get("results")
    if raw_results is None:
        raw_results = []
    elif not isinstance(raw_results, list):
        logger.warning("Adzuna API returned non-list results field: %s", type(raw_results).__name__)
        return _error_response(
            "Malformed response from Adzuna API: 'results' must be a list.",
            page=resolved_page,
            results_per_page=resolved_rpp,
            country=resolved_country,
        )

    postings: list[JobPosting] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        postings.append(parse_adzuna_posting(item, resolved_country))

    total_results = _safe_parse_count(payload.get("count"), fallback=len(postings))

    return {
        "status": "ok",
        "postings": postings,
        "total_results": total_results,
        "page": resolved_page,
        "results_per_page": resolved_rpp,
        "country": resolved_country,
        "error": None,
    }


@tool
def search_adzuna_jobs(
    role: str,
    location: Optional[str] = None,
    results_per_page: int = DEFAULT_RESULTS_PER_PAGE,
    page: int = 1,
    country: Optional[str] = None,
) -> dict[str, Any]:
    """Search live job postings from the Adzuna Jobs API.

    Args:
        role: Target job title or role keywords to search for.
        location: Optional city, region, or location filter.
        results_per_page: Number of results per page (1-50, default 20).
        page: 1-based page number to retrieve (default 1).
        country: Optional 2-letter Adzuna country code (defaults to ADZUNA_COUNTRY).

    Returns:
        Dictionary with `status`, `postings` (list of `JobPosting`),
        `total_results`, `page`, `results_per_page`, `country`, and `error`.
    """
    return fetch_adzuna_jobs(
        role=role,
        location=location,
        results_per_page=results_per_page,
        page=page,
        country=country,
    )
