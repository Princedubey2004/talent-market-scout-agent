"""Mocked unit tests for Gemini integration in intake, clarification, and planning nodes."""

import unittest
from unittest.mock import MagicMock, patch

from app.nodes.clarification import clarification_node
from app.nodes.intake import IntakeExtraction, intake_node
from app.nodes.planning import SearchPlanOutput, planning_node


class TestNodesLLMIntegration(unittest.TestCase):
    """Test Gemini-backed intake, clarification, and planning nodes using mocks."""

    def test_intake_clear_hiring_request(self) -> None:
        """Clear hiring request extracts structured fields and marks request clear."""
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = IntakeExtraction(
            role="Senior Python Engineer",
            location="Bengaluru, India",
            seniority="Senior",
            work_mode="hybrid",
            currency="INR",
            is_request_clear=True,
        )
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured

        raw = "Looking for a Senior Python Engineer in Bengaluru, hybrid, INR"
        with patch("app.nodes.intake.get_llm", return_value=mock_llm):
            result = intake_node({"raw_request": raw})

        self.assertEqual(result["raw_request"], raw)
        self.assertEqual(result["role"], "Senior Python Engineer")
        self.assertEqual(result["location"], "Bengaluru, India")
        self.assertEqual(result["seniority"], "Senior")
        self.assertEqual(result["work_mode"], "hybrid")
        self.assertEqual(result["currency"], "INR")
        self.assertTrue(result["is_request_clear"])
        self.assertEqual(result["errors"], [])

    def test_intake_missing_role(self) -> None:
        """Missing role marks request unclear and does not invent a role."""
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = IntakeExtraction(
            role=None,
            location="Mumbai, India",
            is_request_clear=False,
        )
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured

        with patch("app.nodes.intake.get_llm", return_value=mock_llm):
            result = intake_node({"raw_request": "We are hiring in Mumbai"})

        self.assertIsNone(result["role"])
        self.assertEqual(result["location"], "Mumbai, India")
        self.assertFalse(result["is_request_clear"])

    def test_intake_missing_location(self) -> None:
        """Missing location marks request unclear and does not invent a location."""
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = IntakeExtraction(
            role="Data Engineer",
            location=None,
            is_request_clear=False,
        )
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured

        with patch("app.nodes.intake.get_llm", return_value=mock_llm):
            result = intake_node({"raw_request": "Need a Data Engineer"})

        self.assertEqual(result["role"], "Data Engineer")
        self.assertIsNone(result["location"])
        self.assertFalse(result["is_request_clear"])

    def test_clarification_skips_when_role_and_location_clear(self) -> None:
        """Clarification node does not interrupt when role and location are clear."""
        with patch("app.nodes.clarification.interrupt") as mock_interrupt:
            result = clarification_node(
                {"role": "Backend Engineer", "location": "Pune"}
            )
        mock_interrupt.assert_not_called()
        self.assertTrue(result["is_request_clear"])

    def test_planning_output(self) -> None:
        """Planning node returns relevant search titles, location, and default target=20."""
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = SearchPlanOutput(
            search_titles=[
                "Senior Backend Engineer",
                "Backend Python Developer",
                "Senior Software Engineer - Backend",
            ],
            date_range="30d",
            target_postings=20,
        )
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured

        with patch("app.nodes.planning.get_llm", return_value=mock_llm):
            result = planning_node(
                {
                    "role": "Senior Backend Engineer",
                    "location": "Bengaluru, India",
                    "seniority": "Senior",
                }
            )

        self.assertEqual(
            result["search_titles"],
            [
                "Senior Backend Engineer",
                "Backend Python Developer",
                "Senior Software Engineer - Backend",
            ],
        )
        self.assertEqual(result["search_location"], "Bengaluru, India")
        self.assertEqual(result["date_range"], "30d")
        self.assertEqual(result["target_postings"], 20)
        self.assertEqual(result["errors"], [])

    def test_gemini_api_failure_handled_gracefully(self) -> None:
        """Gemini API failures record safe errors without fabricating results or leaking keys."""
        with patch(
            "app.nodes.intake.get_llm",
            side_effect=RuntimeError("API failure with secret_key_xyz"),
        ):
            intake_result = intake_node({"raw_request": "Need a ML Engineer in Delhi"})

        self.assertFalse(intake_result["is_request_clear"])
        self.assertIsNone(intake_result["role"])
        self.assertIsNone(intake_result["location"])
        self.assertEqual(len(intake_result["errors"]), 1)
        self.assertNotIn("secret_key_xyz", intake_result["errors"][0])

        with patch(
            "app.nodes.planning.get_llm",
            side_effect=RuntimeError("API failure with secret_key_xyz"),
        ):
            planning_result = planning_node(
                {"role": "ML Engineer", "location": "Delhi"}
            )

        self.assertEqual(planning_result["search_titles"], ["ML Engineer"])
        self.assertEqual(planning_result["search_location"], "Delhi")
        self.assertEqual(planning_result["target_postings"], 20)
        self.assertEqual(len(planning_result["errors"]), 1)
        self.assertNotIn("secret_key_xyz", planning_result["errors"][0])


if __name__ == "__main__":
    unittest.main()
