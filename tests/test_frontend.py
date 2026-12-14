"""Unit tests for Streamlit frontend helpers and graph wiring."""

import unittest
from types import SimpleNamespace

from frontend.streamlit_app import (
    AUTO_OPTION,
    build_initial_state,
    extract_interrupt_questions,
    format_report_filename,
    sanitize_error_message,
)


class TestStreamlitFrontend(unittest.TestCase):
    """Test frontend helper functions without starting a Streamlit server."""

    def test_build_initial_state_valid_and_optional_fields(self) -> None:
        """Builds valid initial state and omits Auto sidebar options."""
        state = build_initial_state(
            raw_request="  Senior Python Engineer in Bengaluru  ",
            seniority="Senior",
            work_mode=AUTO_OPTION,
            currency="INR",
            target_postings=30,
        )
        self.assertEqual(state["raw_request"], "Senior Python Engineer in Bengaluru")
        self.assertEqual(state["seniority"], "Senior")
        self.assertNotIn("work_mode", state)
        self.assertEqual(state["currency"], "INR")
        self.assertEqual(state["target_postings"], 30)

    def test_build_initial_state_rejects_empty_input(self) -> None:
        """Empty or whitespace-only hiring request raises ValueError."""
        with self.assertRaises(ValueError):
            build_initial_state("   ")

    def test_extract_interrupt_questions(self) -> None:
        """Extracts clarification questions from LangGraph __interrupt__ payload."""
        fake_result = {
            "__interrupt__": [
                SimpleNamespace(
                    value={
                        "type": "clarification_required",
                        "questions": ["What role?", "Which location?"],
                    }
                )
            ]
        }
        questions = extract_interrupt_questions(fake_result)
        self.assertEqual(questions, ["What role?", "Which location?"])
        self.assertEqual(extract_interrupt_questions({}), [])

    def test_sanitize_error_message_hides_secrets(self) -> None:
        """Sanitized error message never exposes raw exception text or keys."""
        msg = sanitize_error_message(RuntimeError("secret_api_key_12345"))
        self.assertIn("RuntimeError", msg)
        self.assertNotIn("secret_api_key_12345", msg)

    def test_format_report_filename(self) -> None:
        """Generates clean filenames for JSON and Markdown downloads."""
        self.assertEqual(
            format_report_filename("Senior Python Engineer", "json"),
            "talent_market_scout_senior_python_engineer.json",
        )
        self.assertEqual(
            format_report_filename("  ", "md"),
            "talent_market_scout_market_brief.md",
        )


if __name__ == "__main__":
    unittest.main()
