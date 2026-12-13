"""Intake node for parsing and checking clarity of the initial hiring request."""

from typing import Any

from app.state import TalentMarketScoutState


def intake_node(state: TalentMarketScoutState) -> dict[str, Any]:
    """Evaluate the incoming hiring request and determine if clarification is needed.

    Checks whether the essential scoping fields (`role` and `location`) are
    present. No LLM calls are performed in this placeholder implementation.

    Args:
        state: Current `TalentMarketScoutState` dictionary.

    Returns:
        Partial state update with normalized request fields, clarity flag,
        and an audit entry in `run_notes`.
    """
    raw_request = (state.get("raw_request") or "").strip()
    role = (state.get("role") or "").strip() or None
    location = (state.get("location") or "").strip() or None
    seniority = (state.get("seniority") or "").strip() or None
    work_mode = (state.get("work_mode") or "").strip() or None
    currency = (state.get("currency") or "").strip() or None

    explicit_clarity = state.get("is_request_clear")
    if explicit_clarity is not None:
        is_clear = bool(explicit_clarity)
    else:
        is_clear = bool(role and location)

    run_notes = list(state.get("run_notes") or [])
    run_notes.append(
        f"Intake evaluated request (is_request_clear={is_clear})."
    )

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
    }
