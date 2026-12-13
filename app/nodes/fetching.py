"""Job fetching node placeholder (Adzuna integration deferred)."""

from typing import Any

from app.state import TalentMarketScoutState

MAX_FETCH_RETRIES = 2


def fetching_node(state: TalentMarketScoutState) -> dict[str, Any]:
    """Placeholder job-fetching node that tracks retries without fabricating data.

    Preserves existing `postings` and `unique_postings` across retries and
    caps `retry_count` so retries never exceed `MAX_FETCH_RETRIES`.

    Args:
        state: Current `TalentMarketScoutState` dictionary.

    Returns:
        Partial state update preserving existing postings, updating
        `retry_count`, and recording a run note.
    """
    postings = list(state.get("postings") or [])
    unique_postings = list(state.get("unique_postings") or postings)
    current_retries = state.get("retry_count", 0)
    retry_count = min(current_retries + 1, MAX_FETCH_RETRIES)
    target_postings = state.get("target_postings") or 20
    search_complete = len(unique_postings) >= target_postings

    run_notes = list(state.get("run_notes") or [])
    run_notes.append(
        f"Fetching node executed attempt {retry_count}/{MAX_FETCH_RETRIES} "
        "(placeholder; no API call)."
    )

    return {
        "postings": postings,
        "unique_postings": unique_postings,
        "total_fetched": len(postings),
        "retry_count": retry_count,
        "search_complete": search_complete,
        "run_notes": run_notes,
    }
