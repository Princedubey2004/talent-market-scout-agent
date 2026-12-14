"""Focused tests for Talent Market Scout LangGraph workflow."""

import unittest
from unittest.mock import MagicMock, patch

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.graph import (
    MAX_FETCH_RETRIES,
    build_graph,
    build_thread_config,
)
from app.nodes.analysis import BatchSkillExtraction
from app.nodes.intake import IntakeExtraction
from app.nodes.planning import SearchPlanOutput


def _make_mock_llm(structured_response: object) -> MagicMock:
    """Create a mocked Gemini LLM returning a fixed structured output."""
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = structured_response
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    return mock_llm


class TestTalentMarketScoutGraph(unittest.TestCase):
    """Test clarification mapping, thread_id reuse, and retry bounds."""

    def setUp(self) -> None:
        self.graph = build_graph(checkpointer=MemorySaver())
        self.intake_llm = _make_mock_llm(
            IntakeExtraction(role=None, location=None, is_request_clear=False)
        )
        self.planning_llm = _make_mock_llm(
            SearchPlanOutput(
                search_titles=["Target Role"],
                date_range="30d",
                target_postings=20,
            )
        )
        self.analysis_llm = _make_mock_llm(BatchSkillExtraction(items=[]))
        self.reporting_llm = _make_mock_llm({"invalid": "triggers_fast_fallback"})

        self.intake_patcher = patch(
            "app.nodes.intake.get_llm", return_value=self.intake_llm
        )
        self.planning_patcher = patch(
            "app.nodes.planning.get_llm", return_value=self.planning_llm
        )
        self.analysis_patcher = patch(
            "app.nodes.analysis.get_llm", return_value=self.analysis_llm
        )
        self.reporting_patcher = patch(
            "app.nodes.reporting.get_llm", return_value=self.reporting_llm
        )
        self.fetching_tools_patcher = patch(
            "app.nodes.fetching.get_llm_with_tools",
            side_effect=RuntimeError("mocked offline"),
        )
        self.intake_patcher.start()
        self.planning_patcher.start()
        self.analysis_patcher.start()
        self.reporting_patcher.start()
        self.fetching_tools_patcher.start()
        self.addCleanup(self.intake_patcher.stop)
        self.addCleanup(self.planning_patcher.stop)
        self.addCleanup(self.analysis_patcher.stop)
        self.addCleanup(self.reporting_patcher.stop)
        self.addCleanup(self.fetching_tools_patcher.stop)

    def test_dictionary_clarification_answers(self) -> None:
        """Dictionary answers update state fields and preserve clarification_answers."""
        thread_id = "test-dict-answers"
        config = build_thread_config(thread_id)

        paused = self.graph.invoke(
            {"raw_request": "Need an engineer"},
            config=config,
        )
        self.assertIn("__interrupt__", paused)

        resumed = self.graph.invoke(
            Command(
                resume={
                    "role": "Senior Backend Engineer",
                    "location": "Bengaluru, India",
                    "seniority": "Senior",
                    "work_mode": "hybrid",
                    "currency": "INR",
                }
            ),
            config=build_thread_config(thread_id),
        )

        self.assertEqual(resumed["role"], "Senior Backend Engineer")
        self.assertEqual(resumed["location"], "Bengaluru, India")
        self.assertEqual(resumed["seniority"], "Senior")
        self.assertEqual(resumed["work_mode"], "hybrid")
        self.assertEqual(resumed["currency"], "INR")
        self.assertTrue(resumed["is_request_clear"])
        self.assertEqual(
            resumed["clarification_answers"]["role"], "Senior Backend Engineer"
        )
        self.assertEqual(resumed["clarification_answers"]["currency"], "INR")

    def test_list_clarification_answers(self) -> None:
        """List answers map in order to generated questions and update state fields."""
        thread_id = "test-list-answers"
        config = build_thread_config(thread_id)

        paused = self.graph.invoke(
            {"raw_request": "Hiring soon"},
            config=config,
        )
        questions = paused["__interrupt__"][0].value["questions"]
        self.assertEqual(len(questions), 3)

        resumed = self.graph.invoke(
            Command(resume=["Data Engineer", "Mumbai", "Mid"]),
            config=build_thread_config(thread_id),
        )

        self.assertEqual(resumed["role"], "Data Engineer")
        self.assertEqual(resumed["location"], "Mumbai")
        self.assertEqual(resumed["seniority"], "Mid")
        self.assertTrue(resumed["is_request_clear"])
        self.assertEqual(resumed["clarification_answers"][questions[0]], "Data Engineer")
        self.assertEqual(resumed["clarification_answers"][questions[1]], "Mumbai")
        self.assertEqual(resumed["clarification_answers"][questions[2]], "Mid")

    def test_missing_role_and_location_after_clarification(self) -> None:
        """Request is not marked clear when both role and location remain missing."""
        thread_id = "test-missing-role-location"
        config = build_thread_config(thread_id)

        paused = self.graph.invoke(
            {"raw_request": "Help me hire"},
            config=config,
        )
        self.assertIn("__interrupt__", paused)

        resumed = self.graph.invoke(
            Command(resume={"seniority": "Senior", "work_mode": "remote"}),
            config=build_thread_config(thread_id),
        )

        self.assertIsNone(resumed.get("role"))
        self.assertIsNone(resumed.get("location"))
        self.assertFalse(resumed["is_request_clear"])
        self.assertEqual(resumed["seniority"], "Senior")
        self.assertEqual(resumed["work_mode"], "remote")

    def test_reuse_same_thread_id_for_resume(self) -> None:
        """Caller-provided thread_id is preserved across build_thread_config calls."""
        initial_config = build_thread_config()
        generated_thread_id = initial_config["configurable"]["thread_id"]
        self.assertTrue(generated_thread_id.startswith("scout-"))

        reused_config = build_thread_config(generated_thread_id)
        self.assertEqual(reused_config, initial_config)

        paused = self.graph.invoke(
            {"raw_request": "Looking to hire"},
            config=initial_config,
        )
        self.assertIn("__interrupt__", paused)

        resumed = self.graph.invoke(
            Command(resume={"role": "ML Engineer", "location": "Hyderabad"}),
            config=reused_config,
        )
        self.assertEqual(resumed["role"], "ML Engineer")
        self.assertEqual(resumed["location"], "Hyderabad")
        self.assertTrue(resumed["is_request_clear"])

    def test_maximum_two_retries_and_preserve_postings(self) -> None:
        """Fetching stops at MAX_FETCH_RETRIES and preserves existing postings."""
        self.intake_llm.with_structured_output.return_value.invoke.return_value = (
            IntakeExtraction(
                role="Backend Engineer",
                location="Pune",
                is_request_clear=True,
            )
        )
        self.planning_llm.with_structured_output.return_value.invoke.return_value = (
            SearchPlanOutput(
                search_titles=["Backend Engineer"],
                date_range="30d",
                target_postings=20,
            )
        )

        seed_posting = {
            "job_id": "seed-1",
            "title": "Backend Engineer",
            "company": "Seed Corp",
        }
        config = build_thread_config("test-max-retries")

        result = self.graph.invoke(
            {
                "raw_request": "Backend Engineer in Pune",
                "role": "Backend Engineer",
                "location": "Pune",
                "postings": [seed_posting],
                "unique_postings": [seed_posting],
                "target_postings": 20,
            },
            config=config,
        )

        self.assertEqual(result["retry_count"], MAX_FETCH_RETRIES)
        self.assertEqual(MAX_FETCH_RETRIES, 2)
        self.assertEqual(result["postings"], [seed_posting])
        self.assertEqual(result["unique_postings"], [seed_posting])
        self.assertEqual(result["total_fetched"], 1)
        self.assertEqual(result["demand_analysis"]["postings_count"], 1)


if __name__ == "__main__":
    unittest.main()
