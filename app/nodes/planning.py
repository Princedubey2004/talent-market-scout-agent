"""Search planning node for preparing job search parameters."""

from typing import Any

from app.state import TalentMarketScoutState


def planning_node(state: TalentMarketScoutState) -> dict[str, Any]:
    """Build a placeholder search plan from the clarified hiring request.

    Args:
        state: Current `TalentMarketScoutState` dictionary.

    Returns:
        Partial state update with `search_titles`, `search_location`,
        `date_range`, `target_postings`, and `run_notes`.
    """
    role = (state.get("role") or "").strip()
    search_titles = [role] if role else []
    search_location = state.get("location")
    date_range = state.get("date_range") or "30d"
    target_postings = state.get("target_postings") or 20

    run_notes = list(state.get("run_notes") or [])
    run_notes.append("Planning node prepared search parameters (placeholder).")

    return {
        "search_titles": search_titles,
        "search_location": search_location,
        "date_range": date_range,
        "target_postings": target_postings,
        "retry_count": state.get("retry_count", 0),
        "run_notes": run_notes,
    }
