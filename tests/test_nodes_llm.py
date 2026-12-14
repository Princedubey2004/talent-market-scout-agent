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
            intake_result = intake_node({"raw_request": "Need an engineer"})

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

    def test_intake_deterministic_fallback_on_quota_exhaustion(self) -> None:
        """Clear requests extract role/location/seniority deterministically on quota exhaustion."""
        quota_err = RuntimeError("429 RESOURCE_EXHAUSTED: You exceeded your current quota.")

        with patch("app.nodes.intake.get_llm", side_effect=quota_err):
            res1 = intake_node(
                {
                    "raw_request": (
                        "Find recent Data Analyst job opportunities in Bangalore, India. "
                        "Focus on entry-level and junior roles."
                    )
                }
            )
            res2 = intake_node({"raw_request": "Find Python Developer jobs in Mumbai"})
            res3 = intake_node({"raw_request": "Senior Backend Engineer in Texas"})
            res4 = intake_node(
                {
                    "raw_request": (
                        "Entry-level Data Analyst jobs in Bangalore, India (hybrid, INR)"
                    )
                }
            )

        self.assertEqual(res1["role"], "Data Analyst")
        self.assertEqual(res1["location"], "Bangalore, India")
        self.assertEqual(res1["seniority"], "Entry-level / Junior")
        self.assertTrue(res1["is_request_clear"])
        self.assertTrue(any("quota exhausted" in e.lower() for e in res1["errors"]))

        self.assertEqual(res2["role"], "Python Developer")
        self.assertEqual(res2["location"], "Mumbai")
        self.assertTrue(res2["is_request_clear"])

        self.assertEqual(res3["role"], "Backend Engineer")
        self.assertEqual(res3["location"], "Texas")
        self.assertEqual(res3["seniority"], "Senior")
        self.assertTrue(res3["is_request_clear"])

        self.assertEqual(res4["role"], "Data Analyst")
        self.assertEqual(res4["location"], "Bangalore, India")
        self.assertEqual(res4["seniority"], "Entry-level")
        self.assertEqual(res4["work_mode"], "hybrid")
        self.assertEqual(res4["currency"], "INR")
        self.assertTrue(res4["is_request_clear"])

    def test_intake_fallback_still_flags_missing_or_generic_fields(self) -> None:
        """Fallback does not mark missing role, missing location, or generic role clear."""
        quota_err = RuntimeError("429 RESOURCE_EXHAUSTED: You exceeded your current quota.")

        with patch("app.nodes.intake.get_llm", side_effect=quota_err):
            missing_role = intake_node({"raw_request": "We are hiring in Mumbai"})
            missing_loc = intake_node({"raw_request": "Need a Data Engineer"})
            generic_role = intake_node({"raw_request": "Find Engineer jobs in Texas."})

        self.assertIsNone(missing_role["role"])
        self.assertEqual(missing_role["location"], "Mumbai")
        self.assertFalse(missing_role["is_request_clear"])

        self.assertEqual(missing_loc["role"], "Data Engineer")
        self.assertIsNone(missing_loc["location"])
        self.assertFalse(missing_loc["is_request_clear"])

        self.assertIsNone(generic_role["role"])
        self.assertEqual(generic_role["location"], "Texas")
        self.assertFalse(generic_role["is_request_clear"])

    def test_engineering_ambiguous_vs_specific_roles_and_resume(self) -> None:
        """Generic 'engineering' triggers clarification; specific roles are clear."""
        from langgraph.checkpoint.memory import MemorySaver
        from langgraph.types import Command
        from app.graph import build_graph, build_thread_config

        quota_err = RuntimeError("429 RESOURCE_EXHAUSTED: You exceeded your current quota.")
        with patch("app.nodes.intake.get_llm", side_effect=quota_err):
            eng_res = intake_node({"raw_request": "Find engineering jobs in Texas"})
            sw_res = intake_node({"raw_request": "Find Software Engineer jobs in Texas"})
            mech_res = intake_node({"raw_request": "Find Mechanical Engineer jobs in Texas"})
            da_res = intake_node({"raw_request": "Find Data Analyst jobs in Bangalore"})

        self.assertIsNone(eng_res["role"])
        self.assertEqual(eng_res["location"], "Texas")
        self.assertFalse(eng_res["is_request_clear"])

        self.assertEqual(sw_res["role"], "Software Engineer")
        self.assertEqual(sw_res["location"], "Texas")
        self.assertTrue(sw_res["is_request_clear"])

        self.assertEqual(mech_res["role"], "Mechanical Engineer")
        self.assertEqual(mech_res["location"], "Texas")
        self.assertTrue(mech_res["is_request_clear"])

        self.assertEqual(da_res["role"], "Data Analyst")
        self.assertEqual(da_res["location"], "Bangalore")
        self.assertTrue(da_res["is_request_clear"])

        # End-to-end interrupt + Command(resume=...) on the same thread_id
        graph = build_graph(checkpointer=MemorySaver())
        cfg = build_thread_config("test-engineering-interrupt")
        with (
            patch("app.nodes.intake.get_llm", side_effect=quota_err),
            patch("app.nodes.fetching.fetch_adzuna_jobs", return_value={"status": "ok", "postings": [], "error": None}),
        ):
            paused = graph.invoke({"raw_request": "Find engineering jobs in Texas"}, config=cfg)
            self.assertIn("__interrupt__", paused)
            resumed = graph.invoke(
                Command(resume={"role": "Civil Engineer"}),
                config=build_thread_config("test-engineering-interrupt"),
            )

        self.assertEqual(resumed["role"], "Civil Engineer")
        self.assertEqual(resumed["location"], "Texas")
        self.assertTrue(resumed["is_request_clear"])


if __name__ == "__main__":
    unittest.main()
