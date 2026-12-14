"""Intake node for parsing hiring requests using Gemini structured output."""

import logging
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.llm import get_llm
from app.state import TalentMarketScoutState

logger = logging.getLogger(__name__)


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
    "or too vague to search (including overly broad generic titles like 'Engineer', "
    "'Developer', 'Manager', or 'Analyst' without a specialization), set it to "
    "null and set is_request_clear to false."
)


def _clean_str(value: Optional[str]) -> Optional[str]:
    """Normalize optional strings by stripping whitespace and converting blanks to None."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def intake_node(state: TalentMarketScoutState) -> dict[str, Any]:
    """Parse the raw hiring request with Gemini and evaluate request clarity.

    Preserves `raw_request` and any pre-populated state fields. On Gemini API
    failure, records a safe error in `errors` without fabricating fields.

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

    if raw_request:
        try:
            llm = get_llm()
            structured_llm = llm.with_structured_output(IntakeExtraction)
            extracted = structured_llm.invoke(
                [
                    ("system", INTAKE_SYSTEM_PROMPT),
                    ("human", raw_request),
                ]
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
            safe_err = f"Intake LLM error ({type(exc).__name__}): unable to parse request with Gemini."
            logger.warning(safe_err)
            errors.append(safe_err)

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
