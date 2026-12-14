"""Mocked unit tests for the Adzuna-integrated fetching node."""

import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage

from app.graph import route_after_fetching
from app.nodes.fetching import (
    MAX_FETCH_RETRIES,
    fetching_node,
    resolve_country_from_location,
)


def _posting(
    job_id: str,
    title: str,
    company: str = "Acme",
    location: str = "Bengaluru",
    url: str = "https://example.com/job",
) -> dict:
    return {
        "job_id": job_id,
        "title": title,
        "company": company,
        "location": location,
        "work_mode": None,
        "salary_min": None,
        "salary_max": None,
        "salary_currency": None,
        "created_at": None,
        "description": None,
        "skills": [],
        "url": url,
    }


class TestFetchingNode(unittest.TestCase):
    """Test fetching_node without making real Adzuna API calls."""

    def setUp(self) -> None:
        self.llm_tools_patcher = patch(
            "app.nodes.fetching.get_llm_with_tools",
            side_effect=RuntimeError("mocked offline"),
        )
        self.llm_tools_patcher.start()
        self.addCleanup(self.llm_tools_patcher.stop)

    def test_successful_api_response_integration(self) -> None:
        """Fetches real-shaped postings and marks search_complete when target met."""
        batch = [_posting(f"id-{i}", "Python Engineer") for i in range(5)]
        with patch(
            "app.nodes.fetching.fetch_adzuna_jobs",
            return_value={"status": "ok", "postings": batch, "error": None},
        ) as mock_fetch:
            result = fetching_node(
                {
                    "search_titles": ["Python Engineer"],
                    "search_location": "Bengaluru, India",
                    "target_postings": 5,
                }
            )

        mock_fetch.assert_called_once_with(
            role="Python Engineer",
            location="Bengaluru, India",
            results_per_page=5,
            page=1,
            country="in",
        )
        self.assertEqual(result["total_fetched"], 5)
        self.assertEqual(len(result["unique_postings"]), 5)
        self.assertEqual(result["retry_count"], 1)
        self.assertTrue(result["search_complete"])
        self.assertEqual(result["errors"], [])

    def test_multiple_title_variants_and_deduplication(self) -> None:
        """Combines multiple title variants and deduplicates by job_id and fallback."""
        batch_1 = [
            _posting("101", "Senior Python Engineer"),
            _posting("", "Backend Developer", company="Joveo", location="Hyderabad", url="https://x/1"),
        ]
        batch_2 = [
            _posting("101", "Senior Python Engineer"),
            _posting("", "Backend Developer", company="Joveo", location="Hyderabad", url="https://x/1"),
            _posting("102", "Python Backend Developer"),
        ]

        with patch(
            "app.nodes.fetching.fetch_adzuna_jobs",
            side_effect=[
                {"status": "ok", "postings": batch_1, "error": None},
                {"status": "ok", "postings": batch_2, "error": None},
            ],
        ):
            result = fetching_node(
                {
                    "search_titles": ["Senior Python Engineer", "Python Backend Developer"],
                    "search_location": "Hyderabad, India",
                    "target_postings": 20,
                }
            )

        self.assertEqual(result["total_fetched"], 5)
        self.assertEqual(len(result["unique_postings"]), 3)
        self.assertEqual(
            [p["job_id"] for p in result["unique_postings"]],
            ["101", "", "102"],
        )

    def test_india_country_selection(self) -> None:
        """India locations resolve to Adzuna country code 'in'."""
        for loc in ("India", "Bengaluru, India", "Mumbai", "Hyderabad"):
            country, assumption = resolve_country_from_location(loc)
            self.assertEqual(country, "in", msg=f"Failed for {loc}")
            self.assertIsNone(assumption)

    def test_us_texas_country_selection(self) -> None:
        """US and Texas locations resolve to Adzuna country code 'us'."""
        for loc in ("Texas", "Austin, Texas", "Austin, TX", "United States", "New York"):
            country, assumption = resolve_country_from_location(loc)
            self.assertEqual(country, "us", msg=f"Failed for {loc}")
            self.assertIsNone(assumption)

    def test_insufficient_results_and_retry_limit(self) -> None:
        """Insufficient postings trigger retry up to MAX_FETCH_RETRIES=2 then stop."""
        with patch(
            "app.nodes.fetching.fetch_adzuna_jobs",
            return_value={
                "status": "ok",
                "postings": [_posting("1", "Senior ML Engineer")],
                "error": None,
            },
        ) as mock_fetch:
            state_1 = fetching_node(
                {
                    "search_titles": ["Senior ML Engineer"],
                    "search_location": "Austin, Texas",
                    "target_postings": 20,
                }
            )
            self.assertEqual(state_1["retry_count"], 1)
            self.assertFalse(state_1["search_complete"])
            self.assertEqual(route_after_fetching(state_1), "fetching_node")

            state_2 = fetching_node(
                {
                    "search_titles": ["Senior ML Engineer"],
                    "search_location": "Austin, Texas",
                    "target_postings": 20,
                    **state_1,
                }
            )
            self.assertEqual(state_2["retry_count"], MAX_FETCH_RETRIES)
            self.assertEqual(MAX_FETCH_RETRIES, 2)
            self.assertEqual(route_after_fetching(state_2), "analysis_node")
            self.assertGreaterEqual(mock_fetch.call_count, 2)

    def test_api_error_preserves_previously_fetched_postings(self) -> None:
        """Later API failures preserve existing valid postings and record error."""
        existing = [_posting("keep-1", "Data Engineer")]
        with patch(
            "app.nodes.fetching.fetch_adzuna_jobs",
            return_value={
                "status": "error",
                "postings": [],
                "error": "Adzuna API rate limit exceeded (HTTP 429).",
            },
        ):
            result = fetching_node(
                {
                    "search_titles": ["Data Engineer"],
                    "search_location": "Mumbai",
                    "postings": existing,
                    "unique_postings": existing,
                    "target_postings": 20,
                    "retry_count": 1,
                }
            )

        self.assertEqual(result["postings"], existing)
        self.assertEqual(result["unique_postings"], existing)
        self.assertEqual(result["total_fetched"], 1)
        self.assertEqual(len(result["errors"]), 1)
        self.assertIn("429", result["errors"][0])

    def test_empty_results_and_error_never_mark_complete(self) -> None:
        """Empty results or API errors with zero postings leave search_complete=False."""
        with patch(
            "app.nodes.fetching.fetch_adzuna_jobs",
            return_value={"status": "ok", "postings": [], "error": None},
        ):
            empty_res = fetching_node(
                {
                    "search_titles": ["Quantum Architect"],
                    "search_location": "Pune",
                    "target_postings": 20,
                }
            )
        self.assertEqual(empty_res["unique_postings"], [])
        self.assertEqual(empty_res["total_fetched"], 0)
        self.assertFalse(empty_res["search_complete"])

        with patch(
            "app.nodes.fetching.fetch_adzuna_jobs",
            return_value={
                "status": "error",
                "postings": [],
                "error": "Adzuna API returned HTTP 500.",
            },
        ):
            err_res = fetching_node(
                {
                    "search_titles": ["Quantum Architect"],
                    "search_location": "Pune",
                    "target_postings": 20,
                }
            )
        self.assertEqual(err_res["unique_postings"], [])
        self.assertFalse(err_res["search_complete"])
        self.assertEqual(len(err_res["errors"]), 1)

    def test_llm_tool_calling_invokes_search_adzuna_jobs(self) -> None:
        """fetching_node uses get_llm_with_tools() and executes search_adzuna_jobs."""
        batch = [_posting("tc-1", "Backend Engineer")]
        ai_msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_adzuna_jobs",
                    "args": {
                        "role": "Backend Engineer",
                        "location": "Bengaluru, India",
                        "results_per_page": 10,
                        "page": 1,
                        "country": "in",
                    },
                    "id": "call_1",
                }
            ],
        )
        mock_bound_llm = MagicMock()
        mock_bound_llm.invoke.return_value = ai_msg

        with (
            patch("app.nodes.fetching.get_llm_with_tools", return_value=mock_bound_llm) as mock_get_tools,
            patch(
                "app.tools.adzuna.fetch_adzuna_jobs",
                return_value={"status": "ok", "postings": batch, "error": None},
            ) as mock_adzuna,
        ):
            result = fetching_node(
                {
                    "search_titles": ["Backend Engineer"],
                    "search_location": "Bengaluru, India",
                    "target_postings": 10,
                }
            )

        mock_get_tools.assert_called_once()
        mock_bound_llm.invoke.assert_called_once()
        mock_adzuna.assert_called_once_with(
            role="Backend Engineer",
            location="Bengaluru, India",
            results_per_page=10,
            page=1,
            country="in",
        )
        self.assertEqual(len(result["unique_postings"]), 1)
        self.assertEqual(result["unique_postings"][0]["job_id"], "tc-1")

    def test_malformed_tool_calls_fall_back_safely(self) -> None:
        """Malformed LLM tool calls fall back to direct tool execution safely."""
        ai_msg = AIMessage(
            content="",
            tool_calls=[
                {"name": "unknown_tool", "args": {"role": "X"}, "id": "c1"},
                {"name": "search_adzuna_jobs", "args": {"role": "   "}, "id": "c2"},
            ],
        )
        mock_bound_llm = MagicMock()
        mock_bound_llm.invoke.return_value = ai_msg

        with (
            patch("app.nodes.fetching.get_llm_with_tools", return_value=mock_bound_llm),
            patch(
                "app.nodes.fetching.fetch_adzuna_jobs",
                return_value={"status": "ok", "postings": [], "error": None},
            ) as mock_fallback,
        ):
            result = fetching_node(
                {
                    "search_titles": ["Backend Engineer"],
                    "search_location": "Pune, India",
                    "target_postings": 10,
                }
            )

        mock_fallback.assert_called_once()
        self.assertTrue(
            any("malformed tool calls" in n for n in result["run_notes"])
        )

    def test_fetching_retry_skips_gemini_tool_planning(self) -> None:
        """On retry (retry_count > 1), fetching_node skips Gemini to save quota."""
        with (
            patch("app.nodes.fetching.get_llm_with_tools") as mock_get_tools,
            patch(
                "app.nodes.fetching.fetch_adzuna_jobs",
                return_value={"status": "ok", "postings": [], "error": None},
            ),
        ):
            result = fetching_node(
                {
                    "search_titles": ["Senior ML Engineer"],
                    "search_location": "Austin, Texas",
                    "target_postings": 20,
                    "retry_count": 1,
                }
            )

        mock_get_tools.assert_not_called()
        self.assertEqual(result["retry_count"], 2)
        self.assertTrue(
            any("skipped Gemini tool re-planning" in n for n in result["run_notes"])
        )


if __name__ == "__main__":
    unittest.main()
