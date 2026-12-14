"""End-to-end integration tests for Talent Market Scout LangGraph workflow."""

import json
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.graph import (
    MAX_FETCH_RETRIES,
    build_graph,
    build_thread_config,
    talent_market_scout_graph,
)
from app.nodes.analysis import BatchSkillExtraction, PostingSkillItem
from app.nodes.intake import IntakeExtraction
from app.nodes.planning import SearchPlanOutput
from app.schemas.report import HiringOutlook, MarketBriefModel


def _make_structured_llm(return_value: object = None, side_effect: object = None) -> MagicMock:
    mock_structured = MagicMock()
    if side_effect is not None:
        mock_structured.invoke.side_effect = side_effect
    else:
        mock_structured.invoke.return_value = return_value
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    return mock_llm


def _sample_postings(count: int = 5) -> list[dict]:
    now_iso = datetime.now(timezone.utc).isoformat()
    return [
        {
            "job_id": f"job-{i}",
            "title": "Senior Python Engineer",
            "company": "Joveo" if i % 2 == 0 else "Acme",
            "location": "Bengaluru, India",
            "work_mode": "hybrid",
            "salary_min": 2000000.0 + (i * 100000.0),
            "salary_max": 2500000.0 + (i * 100000.0),
            "salary_currency": "INR",
            "created_at": now_iso,
            "description": "Annual salary. Build Python and FastAPI services.",
            "skills": [],
            "url": f"https://example.com/job-{i}",
        }
        for i in range(count)
    ]


class TestGraphEndToEndIntegration(unittest.TestCase):
    """Verify full LangGraph workflow execution with mocked Gemini and Adzuna."""

    def test_compiled_graph_uses_memory_saver_and_registers_all_nodes(self) -> None:
        """Exported talent_market_scout_graph has MemorySaver and all 6 nodes."""
        self.assertIsInstance(talent_market_scout_graph.checkpointer, MemorySaver)
        nodes = set(talent_market_scout_graph.get_graph().nodes.keys())
        self.assertTrue(
            {
                "__start__",
                "intake_node",
                "clarification_node",
                "planning_node",
                "fetching_node",
                "analysis_node",
                "reporting_node",
                "__end__",
            }.issubset(nodes)
        )

    def test_complete_clear_request_workflow(self) -> None:
        """Clear request skips clarification and propagates state to final report."""
        graph = build_graph(checkpointer=MemorySaver())
        postings = _sample_postings(5)

        intake_llm = _make_structured_llm(
            IntakeExtraction(
                role="Senior Python Engineer",
                location="Bengaluru, India",
                seniority="Senior",
                work_mode="hybrid",
                currency="INR",
                is_request_clear=True,
            )
        )
        planning_llm = _make_structured_llm(
            SearchPlanOutput(
                search_titles=["Senior Python Engineer"],
                date_range="30d",
                target_postings=5,
            )
        )
        analysis_llm = _make_structured_llm(
            BatchSkillExtraction(
                items=[
                    PostingSkillItem(posting_index=i, skills=["Python", "FastAPI"])
                    for i in range(5)
                ]
            )
        )
        reporting_llm = _make_structured_llm(
            MarketBriefModel(
                role="Senior Python Engineer",
                location="Bengaluru, India",
                summary="Active hiring for Senior Python Engineers in Bengaluru.",
                total_postings=5,
                recent_postings=5,
                hiring_outlook=HiringOutlook.HARD_TO_FILL,
                hiring_outlook_reason="Small sample of 5 postings in target market.",
                recommendations=["Prioritize Python and FastAPI experience."],
            )
        )

        config = build_thread_config("e2e-clear-1")
        ai_tool_msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_adzuna_jobs",
                    "args": {
                        "role": "Senior Python Engineer",
                        "location": "Bengaluru, India",
                        "results_per_page": 5,
                        "page": 1,
                        "country": "in",
                    },
                    "id": "call_e2e_1",
                }
            ],
        )
        mock_bound_llm = MagicMock()
        mock_bound_llm.invoke.return_value = ai_tool_msg

        with (
            patch("app.nodes.intake.get_llm", return_value=intake_llm),
            patch("app.nodes.planning.get_llm", return_value=planning_llm),
            patch("app.nodes.fetching.get_llm_with_tools", return_value=mock_bound_llm),
            patch("app.nodes.analysis.get_llm", return_value=analysis_llm),
            patch("app.nodes.reporting.get_llm", return_value=reporting_llm),
            patch(
                "app.tools.adzuna.fetch_adzuna_jobs",
                return_value={"status": "ok", "postings": postings, "error": None},
            ),
        ):
            result = graph.invoke(
                {"raw_request": "Hiring Senior Python Engineer in Bengaluru, hybrid, INR"},
                config=config,
            )

        mock_bound_llm.invoke.assert_called_once()

        self.assertEqual(result["clarification_attempts"], 0)
        self.assertTrue(result["search_complete"])
        self.assertEqual(result["retry_count"], 1)
        self.assertEqual(len(result["unique_postings"]), 5)
        self.assertEqual(result["demand_analysis"]["postings_count"], 5)
        self.assertEqual(result["salary_analysis"]["sample_size"], 5)
        self.assertEqual(
            {item["skill"] for item in result["skills_analysis"]["top_items"]},
            {"Python", "FastAPI"},
        )
        self.assertEqual(result["top_employers"][0]["company"], "Joveo")
        self.assertEqual(result["hiring_outlook"], "Hard to fill")
        self.assertIn("## Executive Summary", result["report_markdown"])
        json.dumps(result["report_json"])

    def test_ambiguous_request_pause_and_same_thread_resume(self) -> None:
        """Ambiguous request pauses via interrupt() and resumes on the same thread_id."""
        graph = build_graph(checkpointer=MemorySaver())
        postings = _sample_postings(3)

        intake_llm = _make_structured_llm(
            IntakeExtraction(role=None, location=None, is_request_clear=False)
        )
        planning_llm = _make_structured_llm(
            SearchPlanOutput(
                search_titles=["Data Engineer"],
                date_range="30d",
                target_postings=3,
            )
        )
        analysis_llm = _make_structured_llm(BatchSkillExtraction(items=[]))
        reporting_llm = _make_structured_llm(side_effect=RuntimeError("offline"))

        thread_id = "e2e-ambiguous-1"
        config = build_thread_config(thread_id)

        with (
            patch("app.nodes.intake.get_llm", return_value=intake_llm),
            patch("app.nodes.planning.get_llm", return_value=planning_llm),
            patch(
                "app.nodes.fetching.get_llm_with_tools",
                side_effect=RuntimeError("offline"),
            ),
            patch("app.nodes.analysis.get_llm", return_value=analysis_llm),
            patch("app.nodes.reporting.get_llm", return_value=reporting_llm),
            patch(
                "app.nodes.fetching.fetch_adzuna_jobs",
                return_value={"status": "ok", "postings": postings, "error": None},
            ),
        ):
            paused = graph.invoke({"raw_request": "Need help hiring"}, config=config)
            self.assertIn("__interrupt__", paused)

            resumed = graph.invoke(
                Command(resume={"role": "Data Engineer", "location": "Mumbai, India"}),
                config=build_thread_config(thread_id),
            )

        self.assertEqual(resumed["clarification_attempts"], 1)
        self.assertEqual(resumed["role"], "Data Engineer")
        self.assertEqual(resumed["location"], "Mumbai, India")
        self.assertEqual(len(resumed["unique_postings"]), 3)
        self.assertEqual(resumed["market_brief"]["role"], "Data Engineer")
        self.assertIn("## Hiring Outlook", resumed["report_markdown"])

    def test_fetching_retry_exhaustion_and_api_failure_handling(self) -> None:
        """Retries cap at MAX_FETCH_RETRIES=2 and preserve postings when later API fails."""
        graph = build_graph(checkpointer=MemorySaver())
        first_batch = _sample_postings(2)

        intake_llm = _make_structured_llm(
            IntakeExtraction(
                role="Backend Engineer",
                location="Austin, Texas",
                is_request_clear=True,
            )
        )
        planning_llm = _make_structured_llm(
            SearchPlanOutput(
                search_titles=["Backend Engineer"],
                date_range="30d",
                target_postings=20,
            )
        )
        analysis_llm = _make_structured_llm(BatchSkillExtraction(items=[]))
        reporting_llm = _make_structured_llm(side_effect=RuntimeError("LLM unavailable"))

        config = build_thread_config("e2e-retry-fail")
        with (
            patch("app.nodes.intake.get_llm", return_value=intake_llm),
            patch("app.nodes.planning.get_llm", return_value=planning_llm),
            patch(
                "app.nodes.fetching.get_llm_with_tools",
                side_effect=RuntimeError("offline"),
            ),
            patch("app.nodes.analysis.get_llm", return_value=analysis_llm),
            patch("app.nodes.reporting.get_llm", return_value=reporting_llm),
            patch(
                "app.nodes.fetching.fetch_adzuna_jobs",
                side_effect=[
                    {"status": "ok", "postings": first_batch, "error": None},
                    {
                        "status": "error",
                        "postings": [],
                        "error": "Adzuna API rate limit exceeded (HTTP 429).",
                    },
                ],
            ),
        ):
            result = graph.invoke(
                {"raw_request": "Backend Engineer in Austin, Texas"},
                config=config,
            )

        self.assertEqual(result["retry_count"], MAX_FETCH_RETRIES)
        self.assertEqual(len(result["unique_postings"]), 2)
        self.assertTrue(any("429" in err for err in result["errors"]))
        self.assertTrue(any("fallback" in note for note in result["run_notes"]))
        self.assertEqual(result["hiring_outlook"], "Hard to fill")
        json.dumps(result["report_json"])

    def test_empty_job_results_end_to_end(self) -> None:
        """Empty Adzuna results complete cleanly with Hard to fill fallback report."""
        graph = build_graph(checkpointer=MemorySaver())

        intake_llm = _make_structured_llm(
            IntakeExtraction(
                role="Quantum Architect",
                location="Pune, India",
                is_request_clear=True,
            )
        )
        planning_llm = _make_structured_llm(
            SearchPlanOutput(
                search_titles=["Quantum Architect"],
                date_range="30d",
                target_postings=20,
            )
        )
        reporting_llm = _make_structured_llm(side_effect=RuntimeError("offline"))

        config = build_thread_config("e2e-empty")
        with (
            patch("app.nodes.intake.get_llm", return_value=intake_llm),
            patch("app.nodes.planning.get_llm", return_value=planning_llm),
            patch(
                "app.nodes.fetching.get_llm_with_tools",
                side_effect=RuntimeError("offline"),
            ),
            patch("app.nodes.reporting.get_llm", return_value=reporting_llm),
            patch(
                "app.nodes.fetching.fetch_adzuna_jobs",
                return_value={"status": "ok", "postings": [], "error": None},
            ),
        ):
            result = graph.invoke(
                {"raw_request": "Quantum Architect in Pune"},
                config=config,
            )

        self.assertEqual(result["retry_count"], MAX_FETCH_RETRIES)
        self.assertEqual(result["unique_postings"], [])
        self.assertEqual(result["market_brief"]["total_postings"], 0)
        self.assertEqual(result["hiring_outlook"], "Hard to fill")
        self.assertIn("No valid salary data disclosed", result["report_markdown"])
        json.dumps(result["report_json"])

    def test_engineering_in_texas_interrupts_before_fetching_and_resumes_same_thread(self) -> None:
        """'Find engineering jobs in Texas.' pauses at interrupt() under quota exhaustion and resumes."""
        graph = build_graph(checkpointer=MemorySaver())
        quota_err = RuntimeError("429 RESOURCE_EXHAUSTED: You exceeded your current quota.")
        postings = _sample_postings(3)
        for p in postings:
            p["title"] = "Civil Engineer"
            p["location"] = "Austin, Texas"
            p["salary_currency"] = "USD"

        thread_id = "e2e-engineering-texas"
        cfg = build_thread_config(thread_id)

        with (
            patch("app.nodes.intake.get_llm", side_effect=quota_err),
            patch("app.nodes.planning.get_llm", side_effect=quota_err),
            patch("app.nodes.fetching.get_llm_with_tools", side_effect=quota_err),
            patch("app.nodes.analysis.get_llm", side_effect=quota_err),
            patch("app.nodes.reporting.get_llm", side_effect=quota_err),
            patch(
                "app.nodes.fetching.fetch_adzuna_jobs",
                return_value={"status": "ok", "postings": postings, "error": None},
            ) as mock_fetch,
        ):
            paused = graph.invoke(
                {"raw_request": "Find engineering jobs in Texas."},
                config=cfg,
            )
            self.assertIn("__interrupt__", paused)
            mock_fetch.assert_not_called()

            snapshot = graph.get_state(cfg)
            self.assertIsNone(snapshot.values.get("role"))
            self.assertEqual(snapshot.values.get("location"), "Texas")
            self.assertFalse(snapshot.values.get("is_request_clear"))

            resumed = graph.invoke(
                Command(resume={"role": "Civil Engineer"}),
                config=build_thread_config(thread_id),
            )
            self.assertGreaterEqual(mock_fetch.call_count, 1)

        self.assertEqual(resumed["role"], "Civil Engineer")
        self.assertEqual(resumed["location"], "Texas")
        self.assertTrue(resumed["is_request_clear"])
        self.assertEqual(len(resumed["unique_postings"]), 3)
        self.assertIn("## Executive Summary", resumed["report_markdown"])


if __name__ == "__main__":
    unittest.main()
