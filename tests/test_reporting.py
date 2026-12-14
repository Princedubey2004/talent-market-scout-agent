"""Mocked unit tests for Final Report Generation in app/nodes/reporting.py."""

import json
import unittest
from unittest.mock import MagicMock, patch

from app.nodes.reporting import reporting_node
from app.schemas.report import HiringOutlook, MarketBriefModel


def _sample_analysis_state() -> dict:
    return {
        "role": "Senior Python Engineer",
        "location": "Bengaluru, India",
        "search_titles": ["Senior Python Engineer", "Backend Python Developer"],
        "demand_analysis": {
            "summary": "Analyzed 25 unique postings; 15 recent.",
            "key_findings": ["25 unique postings analyzed."],
            "metrics": {"total_postings": 25, "recent_postings": 15, "dated_postings": 25},
            "postings_count": 25,
            "confidence": "high",
            "confidence_reason": "Supported by 25 unique postings with 100% completeness.",
        },
        "salary_analysis": {
            "currency": "INR",
            "salary_period": "yearly",
            "sample_size": 10,
            "min_salary": 1800000.0,
            "max_salary": 3600000.0,
            "median_salary": 2600000.0,
            "mean_salary": 2650000.0,
            "p25_salary": 2100000.0,
            "p75_salary": 3100000.0,
            "salary_groups": [
                {
                    "currency": "INR",
                    "salary_period": "yearly",
                    "sample_size": 10,
                    "min_salary": 1800000.0,
                    "max_salary": 3600000.0,
                    "median_salary": 2600000.0,
                    "mean_salary": 2650000.0,
                    "p25_salary": 2100000.0,
                    "p75_salary": 3100000.0,
                },
                {
                    "currency": "USD",
                    "salary_period": "monthly",
                    "sample_size": 2,
                    "min_salary": 8000.0,
                    "max_salary": 10000.0,
                    "median_salary": 9000.0,
                    "mean_salary": 9000.0,
                    "p25_salary": 8500.0,
                    "p75_salary": 9500.0,
                },
            ],
            "notes": ["Salary disclosure rate: 48.0% (12/25 postings)."],
        },
        "skills_analysis": {
            "summary": "Top in-demand skills: Python, FastAPI.",
            "key_findings": ["Python: 20 postings (80.0%)"],
            "top_items": [
                {"skill": "Python", "count": 20, "percentage": 80.0},
                {"skill": "FastAPI", "count": 12, "percentage": 48.0},
            ],
            "postings_count": 22,
            "confidence": "high",
            "confidence_reason": "Supported by 22 postings with extracted skills.",
        },
        "top_employers": [
            {"company": "Joveo", "postings_count": 4, "percentage": 16.0},
            {"company": "Acme", "postings_count": 3, "percentage": 12.0},
            {"company": "Beta", "postings_count": 2, "percentage": 8.0},
            {"company": "Gamma", "postings_count": 2, "percentage": 8.0},
            {"company": "Delta", "postings_count": 2, "percentage": 8.0},
        ],
        "assumptions": ["Salary currency inferred from Adzuna country code."],
        "run_notes": ["Analysis completed."],
    }


class TestReportingNode(unittest.TestCase):
    """Test reporting_node structured output, fallback, JSON, and Markdown."""

    def test_valid_structured_report_and_json_serialization(self) -> None:
        """Valid Gemini response produces validated MarketBriefModel and JSON output."""
        llm_brief = MarketBriefModel(
            role="Senior Python Engineer",
            location="Bengaluru, India",
            summary="Strong demand for Senior Python Engineers in Bengaluru.",
            total_postings=25,
            recent_postings=15,
            hiring_outlook=HiringOutlook.COMPETITIVE,
            hiring_outlook_reason="High posting volume across 5 active employers.",
            recommendations=[
                "Target Senior Python Engineer and Backend Python Developer titles.",
                "Position compensation near 2,600,000 INR yearly median.",
                "Prioritize Python (20/25) and FastAPI (12/25) during screening.",
            ],
        )
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = llm_brief
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured

        with patch("app.nodes.reporting.get_llm", return_value=mock_llm):
            result = reporting_node(_sample_analysis_state())

        self.assertEqual(result["hiring_outlook"], "Competitive")
        self.assertIn(
            result["hiring_outlook"],
            {"Favourable", "Competitive", "Hard to fill"},
        )
        self.assertEqual(result["market_brief"]["total_postings"], 25)
        self.assertEqual(result["market_brief"]["recent_postings"], 15)
        self.assertEqual(
            result["market_brief"]["salary_analysis"]["salary_disclosure_percentage"],
            48.0,
        )
        self.assertEqual(
            len(result["market_brief"]["salary_analysis"]["salary_groups"]),
            2,
        )
        self.assertEqual(len(result["market_brief"]["insights"]), 2)
        self.assertEqual(result["market_brief"]["insights"][0]["postings_count"], 25)
        self.assertEqual(len(result["market_brief"]["recommendations"]), 3)

        serialized = json.dumps(result["report_json"])
        self.assertIsInstance(serialized, str)
        self.assertEqual(result["errors"], [])

    def test_markdown_contains_all_required_sections(self) -> None:
        """Markdown report contains all required section headings and grouped salaries."""
        with patch("app.nodes.reporting.get_llm", side_effect=RuntimeError("offline")):
            result = reporting_node(_sample_analysis_state())

        md = result["report_markdown"]
        for heading in (
            "## Executive Summary",
            "## Market Demand",
            "## Salary Analysis",
            "## Most Demanded Skills",
            "## Top Employers",
            "## Key Insights",
            "## Hiring Outlook",
            "## Recommendations",
            "## Assumptions and Limitations",
        ):
            self.assertIn(heading, md)

        self.assertIn("INR (yearly, n=10)", md)
        self.assertIn("USD (monthly, n=2)", md)
        self.assertIn("Python", md)
        self.assertIn("Joveo", md)

    def test_gemini_api_failure_and_invalid_output_trigger_fallback(self) -> None:
        """API errors and invalid Gemini outputs trigger deterministic fallback safely."""
        with patch(
            "app.nodes.reporting.get_llm",
            side_effect=RuntimeError("API error with secret_token_abc"),
        ):
            api_err_res = reporting_node(_sample_analysis_state())

        self.assertEqual(api_err_res["hiring_outlook"], "Competitive")
        self.assertEqual(len(api_err_res["errors"]), 1)
        self.assertNotIn("secret_token_abc", api_err_res["errors"][0])
        self.assertTrue(
            any("deterministic fallback" in n for n in api_err_res["run_notes"])
        )
        self.assertEqual(len(api_err_res["market_brief"]["recommendations"]), 3)

        mock_structured = MagicMock()
        mock_structured.invoke.return_value = {"invalid": "payload"}
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured

        with patch("app.nodes.reporting.get_llm", return_value=mock_llm):
            invalid_res = reporting_node(_sample_analysis_state())

        self.assertEqual(invalid_res["hiring_outlook"], "Competitive")
        self.assertEqual(len(invalid_res["errors"]), 1)
        self.assertTrue(
            any("deterministic fallback" in n for n in invalid_res["run_notes"])
        )

    def test_empty_postings_and_low_volume_searches(self) -> None:
        """Empty postings and low-volume searches produce valid reports and Hard to fill outlook."""
        with patch("app.nodes.reporting.get_llm", side_effect=RuntimeError("offline")):
            empty_res = reporting_node(
                {
                    "role": "Quantum Architect",
                    "location": "Pune",
                    "demand_analysis": {
                        "summary": "No postings found.",
                        "metrics": {"total_postings": 0, "recent_postings": 0},
                        "postings_count": 0,
                        "confidence": "low",
                        "confidence_reason": "No unique postings available.",
                    },
                    "salary_analysis": {"sample_size": 0, "salary_groups": []},
                    "skills_analysis": {
                        "summary": "No skills.",
                        "top_items": [],
                        "postings_count": 0,
                        "confidence": "low",
                        "confidence_reason": "No postings.",
                    },
                    "top_employers": [],
                }
            )

        self.assertEqual(empty_res["hiring_outlook"], "Hard to fill")
        self.assertEqual(empty_res["market_brief"]["total_postings"], 0)
        self.assertEqual(
            empty_res["market_brief"]["salary_analysis"]["salary_disclosure_percentage"],
            0.0,
        )
        self.assertIn("No valid salary data disclosed", empty_res["report_markdown"])
        json.dumps(empty_res["report_json"])

        with patch("app.nodes.reporting.get_llm", side_effect=RuntimeError("offline")):
            low_vol_res = reporting_node(
                {
                    "role": "Rust Compiler Engineer",
                    "location": "Bengaluru",
                    "demand_analysis": {
                        "summary": "Analyzed 3 unique postings.",
                        "metrics": {"total_postings": 3, "recent_postings": 1},
                        "postings_count": 3,
                        "confidence": "low",
                        "confidence_reason": "Low sample size (3 unique postings).",
                    },
                    "top_employers": [{"company": "StartupX", "postings_count": 2, "percentage": 66.7}],
                }
            )

        self.assertEqual(low_vol_res["hiring_outlook"], "Hard to fill")
        self.assertEqual(low_vol_res["market_brief"]["insights"][0]["confidence"], "low")
        self.assertEqual(low_vol_res["market_brief"]["insights"][0]["postings_count"], 3)

    def test_reporting_skips_gemini_on_zero_postings_or_quota_exhausted(self) -> None:
        """reporting_node skips Gemini when 0 postings or prior quota exhaustion."""
        with patch("app.nodes.reporting.get_llm") as mock_get_llm:
            zero_res = reporting_node(
                {
                    "role": "ML Engineer",
                    "location": "Pune",
                    "demand_analysis": {"metrics": {"total_postings": 0}},
                }
            )
            quota_res = reporting_node(
                {
                    **_sample_analysis_state(),
                    "errors": ["Planning LLM error (quota exhausted: RuntimeError)."],
                }
            )

        mock_get_llm.assert_not_called()
        self.assertEqual(zero_res["hiring_outlook"], "Hard to fill")
        self.assertEqual(quota_res["hiring_outlook"], "Competitive")


if __name__ == "__main__":
    unittest.main()
