"""Market analysis node placeholder."""

from typing import Any

from app.state import TalentMarketScoutState


def analysis_node(state: TalentMarketScoutState) -> dict[str, Any]:
    """Placeholder analysis node that initializes empty analytical structures.

    Does not fabricate market insights or salary figures.

    Args:
        state: Current `TalentMarketScoutState` dictionary.

    Returns:
        Partial state update with placeholder analysis structures and run note.
    """
    postings_count = len(state.get("unique_postings") or [])
    run_notes = list(state.get("run_notes") or [])
    run_notes.append(
        f"Analysis node executed on {postings_count} unique posting(s) (placeholder)."
    )

    return {
        "demand_analysis": state.get("demand_analysis") or {},
        "salary_analysis": state.get("salary_analysis") or {},
        "skills_analysis": state.get("skills_analysis") or {},
        "top_employers": list(state.get("top_employers") or []),
        "run_notes": run_notes,
    }
