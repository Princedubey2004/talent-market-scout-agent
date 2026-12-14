"""Intake node for parsing hiring requests using Gemini structured output."""

import logging
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.llm import (
    get_llm,
    has_quota_exhausted,
    invoke_with_retry,
    is_quota_exhausted_error,
)
from app.state import TalentMarketScoutState

logger = logging.getLogger(__name__)

GENERIC_ROLES = {
    "engineering",
    "engineer",
    "engineers",
    "developer",
    "developers",
    "manager",
    "managers",
    "analyst",
    "analysts",
    "designer",
    "designers",
    "consultant",
    "consultants",
    "specialist",
    "specialists",
    "associate",
    "associates",
    "intern",
    "interns",
    "lead",
    "leads",
}

_CURRENCY_CODES = ("INR", "USD", "GBP", "EUR", "AUD", "CAD", "SGD")

_LEADING_FILLER_RE = re.compile(
    r"^(?:please(?:\s+|$)|find(?:\s+|$)|search(?:\s+for)?(?:\s+|$)|looking\s+for(?:\s+|$)|"
    r"(?:we\s+are\s+|we're\s+)?hiring(?:\s+for)?(?:\s+|$)|need(?:\s+|$)|hire(?:\s+|$)|"
    r"seeking(?:\s+|$)|want(?:\s+|$)|show\s+me(?:\s+|$)|recent(?:\s+|$)|latest(?:\s+|$)|"
    r"new(?:\s+|$)|open(?:\s+|$)|a\s+|an\s+|the\s+)+",
    re.IGNORECASE,
)

_LEADING_SENIORITY_RE = re.compile(
    r"^(?:entry[- ]level|junior|jr\.?|mid[- ]level|senior|sr\.?|staff|principal)\s+",
    re.IGNORECASE,
)

_TRAILING_ROLE_NOUNS_RE = re.compile(
    r"\s+(?:job\s+opportunities|opportunities|openings|positions|roles|jobs|role)\s*$",
    re.IGNORECASE,
)


class IntakeExtraction(BaseModel):
    """Structured fields extracted from a raw hiring request."""

    role: Optional[str] = Field(
        default=None,
        description="Explicitly requested job title or role, or None if missing/ambiguous.",
    )
    location: Optional[str] = Field(
        default=None,
        description="Explicitly requested city, region, or country, or None if missing/ambiguous.",
    )
    seniority: Optional[str] = Field(
        default=None,
        description="Explicitly requested seniority level (e.g., Junior, Mid, Senior), or None.",
    )
    work_mode: Optional[str] = Field(
        default=None,
        description="Explicitly requested work mode (onsite, hybrid, remote), or None.",
    )
    currency: Optional[str] = Field(
        default=None,
        description="Explicitly requested currency code (e.g., INR, USD), or None.",
    )
    is_request_clear: bool = Field(
        default=False,
        description="True only when both role and location are clearly specified.",
    )


INTAKE_SYSTEM_PROMPT = (
    "You are an intake assistant for a talent market research agent. "
    "Extract only explicitly stated hiring parameters from the user's request: "
    "role, location, seniority, work_mode, and currency. "
    "Never invent or guess missing information. If role or location is missing "
    "or too vague to search (including overly broad generic titles or categories "
    "like 'Engineering', 'Engineer', 'Developer', 'Designer', 'Manager', 'Analyst', "
    "or 'Specialist' without a specialization), set it to null and set "
    "is_request_clear to false."
)


def _clean_str(value: Optional[str]) -> Optional[str]:
    """Normalize optional strings by stripping whitespace and converting blanks to None."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _extract_seniority(text: str) -> Optional[str]:
    """Extract explicitly mentioned seniority level from text."""
    lowered = text.lower()
    has_entry = bool(re.search(r"\bentry[- ]level\b", lowered))
    has_junior = bool(re.search(r"\b(?:junior|jr\.?)\b", lowered))
    if has_entry and has_junior:
        return "Entry-level / Junior"
    if has_entry:
        return "Entry-level"
    if has_junior:
        return "Junior"
    if re.search(r"\bmid[- ]level\b", lowered):
        return "Mid-level"
    if re.search(r"\b(?:senior|sr\.?)\b", lowered):
        return "Senior"
    if re.search(r"\bstaff\b", lowered):
        return "Staff"
    if re.search(r"\bprincipal\b", lowered):
        return "Principal"
    if re.search(r"\blead\b", lowered):
        return "Lead"
    return None


def _extract_work_mode(text: str) -> Optional[str]:
    """Extract explicitly mentioned work mode from text."""
    lowered = text.lower()
    if re.search(r"\bhybrid\b", lowered):
        return "hybrid"
    if re.search(r"\b(?:remote|work from home|wfh)\b", lowered):
        return "remote"
    if re.search(r"\b(?:onsite|on-site|in-office)\b", lowered):
        return "onsite"
    return None


def _extract_currency(text: str) -> Optional[str]:
    """Extract explicitly mentioned currency code from text."""
    for code in _CURRENCY_CODES:
        if re.search(rf"\b{code}\b", text, re.IGNORECASE):
            return code
    return None


def _deterministic_fallback_parse(raw_request: str) -> IntakeExtraction:
    """Deterministically extract role, location, seniority, work_mode, and currency.

    Used when Gemini is unavailable or quota is exhausted. Avoids inventing
    missing fields and treats overly generic roles (e.g., 'Engineer') as unclear.
    """
    text = raw_request.strip()
    if not text:
        return IntakeExtraction(is_request_clear=False)

    seniority = _extract_seniority(text)
    work_mode = _extract_work_mode(text)
    currency = _extract_currency(text)

    first_clause = re.split(r"[.;\n]", text, maxsplit=1)[0].strip()

    location: Optional[str] = None
    role_segment = first_clause

    loc_match = re.search(
        r"\bin\s+([A-Za-z][A-Za-z\s,.-]+?)(?=\s*(?:\(|$|\b(?:hybrid|remote|onsite|on-site|focus|with|for)\b))",
        first_clause,
        re.IGNORECASE,
    )
    if loc_match:
        candidate_loc = loc_match.group(1).strip(" ,.-")
        if candidate_loc and candidate_loc.lower() not in {"the", "this", "a", "an"}:
            location = candidate_loc
            role_segment = first_clause[: loc_match.start()].strip()

    role_candidate = _LEADING_FILLER_RE.sub("", role_segment).strip()
    role_candidate = _TRAILING_ROLE_NOUNS_RE.sub("", role_candidate).strip()
    role_candidate = _LEADING_FILLER_RE.sub("", role_candidate).strip()
    role_candidate = _LEADING_SENIORITY_RE.sub("", role_candidate).strip()
    role_candidate = role_candidate.strip(" ,.-")

    role: Optional[str] = None
    if role_candidate and role_candidate.lower() not in GENERIC_ROLES:
        role = role_candidate

    is_clear = bool(role and location)
    return IntakeExtraction(
        role=role,
        location=location,
        seniority=seniority,
        work_mode=work_mode,
        currency=currency,
        is_request_clear=is_clear,
    )


def intake_node(state: TalentMarketScoutState) -> dict[str, Any]:
    """Parse the raw hiring request with Gemini and evaluate request clarity.

    Preserves `raw_request` and any pre-populated state fields. On Gemini API
    failure or quota exhaustion, uses deterministic fallback parsing for
    explicitly stated fields without inventing missing information.

    Args:
        state: Current `TalentMarketScoutState` dictionary.

    Returns:
        Partial state update with extracted request fields, `is_request_clear`,
        `run_notes`, and any `errors`.
    """
    raw_request = (state.get("raw_request") or "").strip()
    role = _clean_str(state.get("role"))
    location = _clean_str(state.get("location"))
    seniority = _clean_str(state.get("seniority"))
    work_mode = _clean_str(state.get("work_mode"))
    currency = _clean_str(state.get("currency"))

    run_notes = list(state.get("run_notes") or [])
    errors = list(state.get("errors") or [])
    llm_clear: Optional[bool] = None

    if raw_request and not (role and location):
        if has_quota_exhausted(errors):
            fallback = _deterministic_fallback_parse(raw_request)
            role = role or fallback.role
            location = location or fallback.location
            seniority = seniority or fallback.seniority
            work_mode = work_mode or fallback.work_mode
            currency = currency or fallback.currency
            llm_clear = fallback.is_request_clear
            run_notes.append(
                "Intake used deterministic fallback parser (Gemini quota exhausted)."
            )
        else:
            try:
                llm = get_llm()
                structured_llm = llm.with_structured_output(IntakeExtraction)
                extracted = invoke_with_retry(
                    structured_llm,
                    [
                        ("system", INTAKE_SYSTEM_PROMPT),
                        ("human", raw_request),
                    ],
                )
                if isinstance(extracted, IntakeExtraction):
                    role = role or _clean_str(extracted.role)
                    location = location or _clean_str(extracted.location)
                    seniority = seniority or _clean_str(extracted.seniority)
                    work_mode = work_mode or _clean_str(extracted.work_mode)
                    currency = currency or _clean_str(extracted.currency)
                    llm_clear = bool(extracted.is_request_clear)
                    run_notes.append("Intake parsed request using Gemini.")
            except Exception as exc:
                if is_quota_exhausted_error(exc):
                    safe_err = f"Intake LLM error (quota exhausted: {type(exc).__name__})."
                else:
                    safe_err = f"Intake LLM error ({type(exc).__name__}): unable to parse request with Gemini."
                logger.warning(safe_err)
                errors.append(safe_err)

                fallback = _deterministic_fallback_parse(raw_request)
                role = role or fallback.role
                location = location or fallback.location
                seniority = seniority or fallback.seniority
                work_mode = work_mode or fallback.work_mode
                currency = currency or fallback.currency
                llm_clear = fallback.is_request_clear
                run_notes.append(
                    "Intake used deterministic fallback parser after Gemini error."
                )
    elif role and location:
        run_notes.append("Intake skipped Gemini: role and location already provided.")

    if role and role.strip().lower() in GENERIC_ROLES:
        role = None
        llm_clear = False
        run_notes.append("Intake flagged generic/ambiguous role for clarification.")

    explicit_clarity = state.get("is_request_clear")
    if explicit_clarity is not None:
        is_clear = bool(explicit_clarity)
    elif llm_clear is not None:
        is_clear = bool(role and location) and llm_clear
    else:
        is_clear = bool(role and location)

    run_notes.append(f"Intake evaluated request (is_request_clear={is_clear}).")

    return {
        "raw_request": raw_request,
        "role": role,
        "location": location,
        "seniority": seniority,
        "work_mode": work_mode,
        "currency": currency,
        "is_request_clear": is_clear,
        "clarification_attempts": state.get("clarification_attempts", 0),
        "run_notes": run_notes,
        "errors": errors,
    }
