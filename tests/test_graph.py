"""Focused tests for Talent Market Scout LangGraph workflow."""

import unittest

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.graph import (
    MAX_FETCH_RETRIES,
    build_graph,
    build_thread_config,
)


class TestTalentMarketScoutGraph(unittest.TestCase):
    """Test clarification mapping, thread_id reuse, and retry bounds."""

    def setUp(self) -> None:
        self.graph = build_graph(checkpointer=MemorySaver())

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
        self.assertEqual(result["demand_analysis"], {})


if __name__ == "__main__":
    unittest.main()
