"""Clarification node implementing human-in-the-loop interruption."""

from typing import Any

from langgraph.types import interrupt

from app.state import TalentMarketScoutState

MAX_CLARIFICATION_QUESTIONS = 3
CLARIFIABLE_FIELDS = ("role", "location", "seniority", "work_mode", "currency")


def _build_clarification_pairs(
    state: TalentMarketScoutState,
) -> list[tuple[str, str]]:
    """Generate 1-3 `(field_name, question)` pairs for missing request details."""
    pairs: list[tuple[str, str]] = []

    if not state.get("role"):
        pairs.append(("role", "What specific job role or title are you hiring for?"))
    if not state.get("location"):
        pairs.append(("location", "Which target city, region, or country should we scout?"))
    if not state.get("seniority"):
        pairs.append(
            (
                "seniority",
                "What seniority level are you targeting (e.g., Junior, Mid, Senior, Staff)?",
            )
        )
    if len(pairs) < MAX_CLARIFICATION_QUESTIONS and not state.get("work_mode"):
        pairs.append(
            (
                "work_mode",
                "What work mode is preferred (onsite, hybrid, or remote)?",
            )
        )

    if not pairs:
        pairs.append(
            (
                "role",
                "Could you confirm the target role, location, and any key must-have skills?",
            )
        )

    return pairs[:MAX_CLARIFICATION_QUESTIONS]


def clarification_node(state: TalentMarketScoutState) -> dict[str, Any]:
    """Pause execution via LangGraph `interrupt()` to gather user clarifications.

    Generates 1-3 targeted questions based on missing fields, pauses graph
    execution for human input, and merges the resumed `Command(resume=...)`
    payload back into the graph state.

    Supports both dictionary answers (keyed by field name) and list answers
    (mapped in order to the generated questions). Does not mark the request
    clear if both `role` and `location` remain missing.

    Args:
        state: Current `TalentMarketScoutState` dictionary.

    Returns:
        Partial state update containing the questions asked, preserved
        `clarification_answers`, updated request fields, and `is_request_clear`.
    """
    if state.get("role") and state.get("location"):
        run_notes = list(state.get("run_notes") or [])
        run_notes.append(
            "Clarification skipped: role and location are already sufficiently clear."
        )
        return {
            "is_request_clear": True,
            "run_notes": run_notes,
        }

    question_pairs = _build_clarification_pairs(state)
    questions = [question for _, question in question_pairs]

    resume_payload = interrupt(
        {
            "type": "clarification_required",
            "questions": questions,
        }
    )

    existing_answers = dict(state.get("clarification_answers") or {})
    field_updates: dict[str, str] = {}

    if isinstance(resume_payload, dict):
        for key, value in resume_payload.items():
            key_str = str(key).strip()
            val_str = str(value).strip() if value is not None else ""
            existing_answers[key_str] = val_str
            if key_str in CLARIFIABLE_FIELDS and val_str:
                field_updates[key_str] = val_str
    elif isinstance(resume_payload, list):
        for idx, answer in enumerate(resume_payload):
            val_str = str(answer).strip() if answer is not None else ""
            if idx < len(question_pairs):
                field_name, question_text = question_pairs[idx]
                existing_answers[question_text] = val_str
                if field_name in CLARIFIABLE_FIELDS and val_str:
                    field_updates[field_name] = val_str
            else:
                existing_answers[f"answer_{idx + 1}"] = val_str
    elif resume_payload is not None:
        val_str = str(resume_payload).strip()
        first_field, first_question = question_pairs[0]
        existing_answers[first_question] = val_str
        if first_field in CLARIFIABLE_FIELDS and val_str:
            field_updates[first_field] = val_str

    resolved_role = field_updates.get("role", state.get("role"))
    resolved_location = field_updates.get("location", state.get("location"))
    is_clear = bool(resolved_role and resolved_location)

    questions_asked = list(state.get("questions_asked") or [])
    questions_asked.extend(questions)

    run_notes = list(state.get("run_notes") or [])
    run_notes.append(
        f"Clarification completed with {len(questions)} question(s) "
        f"(is_request_clear={is_clear})."
    )

    updates: dict[str, Any] = {
        "clarification_questions": questions,
        "clarification_answers": existing_answers,
        "clarification_attempts": state.get("clarification_attempts", 0) + 1,
        "questions_asked": questions_asked,
        "is_request_clear": is_clear,
        "run_notes": run_notes,
    }
    updates.update(field_updates)

    return updates
