"""Reporting node placeholder for final market brief assembly."""

from typing import Any

from app.state import TalentMarketScoutState


def reporting_node(state: TalentMarketScoutState) -> dict[str, Any]:
    """Placeholder reporting node that prepares empty output containers.

    Does not fabricate market insights or LLM-generated summaries.

    Args:
        state: Current `TalentMarketScoutState` dictionary.

    Returns:
        Partial state update with placeholder report fields and run note.
    """
    run_notes = list(state.get("run_notes") or [])
    run_notes.append("Reporting node executed (placeholder).")

    return {
        "market_brief": state.get("market_brief") or {},
        "report_json": state.get("report_json") or {},
        "report_markdown": state.get("report_markdown") or "",
        "hiring_outlook": state.get("hiring_outlook") or "",
        "run_notes": run_notes,
    }
