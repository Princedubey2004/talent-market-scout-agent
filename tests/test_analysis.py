"""Mocked unit tests for Market Analysis Engine in app/nodes/analysis.py."""

import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from app.nodes.analysis import (
    MAX_BATCH_SIZE,
    MAX_DESCRIPTION_CHARS,
    BatchSkillExtraction,
    PostingSkillItem,
    analysis_node,
)


def _mock_skill_llm(items_by_call: list[BatchSkillExtraction]) -> MagicMock:
    mock_structured = MagicMock()
    mock_structured.invoke.side_effect = items_by_call
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    return mock_llm


class TestAnalysisNode(unittest.TestCase):
    """Test demand, salary, skills, top employers, batching, and error handling."""

    def test_salary_statistics_percentiles_and_grouped_periods(self) -> None:
        """Calculates percentiles per (currency, period) without combining periods."""
        postings = [
            {
                "job_id": "1",
                "title": "Engineer (per annum)",
                "salary_min": 100000.0,
                "salary_max": 100000.0,
                "salary_currency": "INR",
                "description": "Annual salary",
            },
            {
                "job_id": "2",
                "title": "Engineer (yearly)",
                "salary_min": 200000.0,
                "salary_max": 200000.0,
                "salary_currency": "INR",
                "description": "Yearly package",
            },
            {
                "job_id": "3",
                "title": "Engineer (annual)",
                "salary_min": 300000.0,
                "salary_max": 300000.0,
                "salary_currency": "INR",
                "description": "Annual CTC",
            },
            {
                "job_id": "4",
                "title": "Engineer (monthly)",
                "salary_min": 50000.0,
                "salary_max": 50000.0,
                "salary_currency": "INR",
                "description": "Paid per month",
            },
            {
                "job_id": "5",
                "title": "Engineer",
                "salary_min": None,
                "salary_max": None,
            },
        ]
        mock_llm = _mock_skill_llm([BatchSkillExtraction(items=[])])
        with patch("app.nodes.analysis.get_llm", return_value=mock_llm):
            result = analysis_node({"unique_postings": postings})

        sal = result["salary_analysis"]
        self.assertEqual(sal["currency"], "INR")
        self.assertEqual(sal["salary_period"], "yearly")
        self.assertEqual(sal["sample_size"], 3)
        self.assertEqual(sal["min_salary"], 100000.0)
        self.assertEqual(sal["max_salary"], 300000.0)
        self.assertEqual(sal["median_salary"], 200000.0)
        self.assertEqual(sal["mean_salary"], 200000.0)
        self.assertEqual(sal["p25_salary"], 150000.0)
        self.assertEqual(sal["p75_salary"], 250000.0)
        self.assertEqual(len(sal["salary_groups"]), 2)
        self.assertEqual(sal["salary_groups"][1]["salary_period"], "monthly")
        self.assertEqual(sal["salary_groups"][1]["min_salary"], 50000.0)
        self.assertTrue(any("80.0%" in n for n in sal["notes"]))
        self.assertTrue(
            any("inferred from the Adzuna country code" in a for a in result["assumptions"])
        )

    def test_mixed_inr_and_usd_salary_groups(self) -> None:
        """INR and USD salaries are grouped separately without currency conversion."""
        postings = [
            {
                "job_id": "1",
                "title": "Eng (annual)",
                "salary_min": 2000000.0,
                "salary_max": 2000000.0,
                "salary_currency": "INR",
            },
            {
                "job_id": "2",
                "title": "Eng (annual)",
                "salary_min": 3000000.0,
                "salary_max": 3000000.0,
                "salary_currency": "INR",
            },
            {
                "job_id": "3",
                "title": "Eng (annual)",
                "salary_min": 150000.0,
                "salary_max": 150000.0,
                "salary_currency": "USD",
            },
        ]
        mock_llm = _mock_skill_llm([BatchSkillExtraction(items=[])])
        with patch("app.nodes.analysis.get_llm", return_value=mock_llm):
            result = analysis_node({"unique_postings": postings})

        groups = result["salary_analysis"]["salary_groups"]
        self.assertEqual(len(groups), 2)
        by_curr = {g["currency"]: g for g in groups}
        self.assertEqual(by_curr["INR"]["sample_size"], 2)
        self.assertEqual(by_curr["INR"]["median_salary"], 2500000.0)
        self.assertEqual(by_curr["USD"]["sample_size"], 1)
        self.assertEqual(by_curr["USD"]["median_salary"], 150000.0)

    def test_unknown_period_and_missing_currency_grouping(self) -> None:
        """Unknown salary periods and missing currencies form independent groups."""
        postings = [
            {
                "job_id": "1",
                "title": "Dev",
                "salary_min": 90000.0,
                "salary_max": 110000.0,
                "salary_currency": None,
            },
            {
                "job_id": "2",
                "title": "Dev",
                "salary_min": 120000.0,
                "salary_max": 120000.0,
                "salary_currency": "USD",
            },
        ]
        mock_llm = _mock_skill_llm([BatchSkillExtraction(items=[])])
        with patch("app.nodes.analysis.get_llm", return_value=mock_llm):
            result = analysis_node({"unique_postings": postings})

        groups = result["salary_analysis"]["salary_groups"]
        self.assertEqual(len(groups), 2)
        self.assertTrue(all(g["salary_period"] == "unknown" for g in groups))
        currencies = {g["currency"] for g in groups}
        self.assertEqual(currencies, {None, "USD"})

    def test_missing_and_invalid_salary_values(self) -> None:
        """Missing, negative, zero, boolean, and min>max salaries are excluded safely."""
        postings = [
            {"job_id": "1", "title": "Dev", "salary_min": None, "salary_max": None},
            {"job_id": "2", "title": "Dev", "salary_min": -50000, "salary_max": 100000},
            {"job_id": "3", "title": "Dev", "salary_min": 0, "salary_max": 0},
            {"job_id": "4", "title": "Dev", "salary_min": 200000, "salary_max": 100000},
            {"job_id": "5", "title": "Dev", "salary_min": True, "salary_max": 100000},
        ]
        mock_llm = _mock_skill_llm([BatchSkillExtraction(items=[])])
        with patch("app.nodes.analysis.get_llm", return_value=mock_llm):
            result = analysis_node({"unique_postings": postings})

        sal = result["salary_analysis"]
        self.assertEqual(sal["sample_size"], 0)
        self.assertIsNone(sal["min_salary"])
        self.assertIsNone(sal["max_salary"])
        self.assertIsNone(sal["median_salary"])
        self.assertEqual(sal["salary_period"], "unknown")
        self.assertTrue(any("Excluded 4 posting(s)" in n for n in sal["notes"]))

    def test_skill_extraction_variant_merging_and_one_count_per_posting(self) -> None:
        """Merges skill variants, counts once per posting, and requires posting evidence."""
        postings = [
            {
                "job_id": "1",
                "title": "Frontend Engineer",
                "description": "Experience with React.js, ReactJS, and Python required.",
            },
            {
                "job_id": "2",
                "title": "Fullstack Engineer",
                "description": "Build UIs with React and NodeJS.",
            },
        ]
        mock_llm = _mock_skill_llm(
            [
                BatchSkillExtraction(
                    items=[
                        PostingSkillItem(
                            posting_index=0,
                            skills=["React.js", "ReactJS", "Python", "Rust"],
                        ),
                        PostingSkillItem(
                            posting_index=1,
                            skills=["React", "Node.js"],
                        ),
                    ]
                )
            ]
        )
        with patch("app.nodes.analysis.get_llm", return_value=mock_llm):
            result = analysis_node({"unique_postings": postings})

        top_items = {item["skill"]: item for item in result["skills_analysis"]["top_items"]}
        self.assertEqual(top_items["React"]["count"], 2)
        self.assertEqual(top_items["React"]["percentage"], 100.0)
        self.assertEqual(top_items["Python"]["count"], 1)
        self.assertEqual(top_items["Node.js"]["count"], 1)
        self.assertNotIn("Rust", top_items)

    def test_java_vs_javascript_and_multiword_skills(self) -> None:
        """Java does not false-match JavaScript; multi-word skills match accurately."""
        postings = [
            {
                "job_id": "1",
                "title": "Frontend Developer",
                "description": "Strong JavaScript and Machine Learning experience.",
            },
            {
                "job_id": "2",
                "title": "Backend Developer",
                "description": "Build REST APIs with Java and Spring.",
            },
        ]
        mock_llm = _mock_skill_llm(
            [
                BatchSkillExtraction(
                    items=[
                        PostingSkillItem(
                            posting_index=0,
                            skills=["Java", "JavaScript", "Machine Learning"],
                        ),
                        PostingSkillItem(
                            posting_index=1,
                            skills=["Java", "REST APIs"],
                        ),
                    ]
                )
            ]
        )
        with patch("app.nodes.analysis.get_llm", return_value=mock_llm):
            result = analysis_node({"unique_postings": postings})

        top_items = {item["skill"]: item for item in result["skills_analysis"]["top_items"]}
        self.assertEqual(top_items["Java"]["count"], 1)
        self.assertEqual(top_items["JavaScript"]["count"], 1)
        self.assertEqual(top_items["Machine Learning"]["count"], 1)
        self.assertEqual(top_items["REST APIs"]["count"], 1)

    def test_top_employers_and_missing_companies(self) -> None:
        """Counts postings per employer and skips missing company names safely."""
        postings = [
            {"job_id": "1", "title": "Eng", "company": "Joveo"},
            {"job_id": "2", "title": "Eng", "company": "Joveo"},
            {"job_id": "3", "title": "Eng", "company": "Acme"},
            {"job_id": "4", "title": "Eng", "company": None},
            {"job_id": "5", "title": "Eng", "company": "   "},
        ]
        mock_llm = _mock_skill_llm([BatchSkillExtraction(items=[])])
        with patch("app.nodes.analysis.get_llm", return_value=mock_llm):
            result = analysis_node({"unique_postings": postings})

        employers = result["top_employers"]
        self.assertEqual(len(employers), 2)
        self.assertEqual(employers[0], {"company": "Joveo", "postings_count": 2, "percentage": 40.0})
        self.assertEqual(employers[1], {"company": "Acme", "postings_count": 1, "percentage": 20.0})
        self.assertTrue(any("missing company names" in n for n in result["run_notes"]))

    def test_large_dataset_batching_over_200_postings(self) -> None:
        """Processes >200 postings in batches of <=200 and truncates descriptions."""
        long_desc = "Python " + ("x" * 2000)
        postings = [
            {
                "job_id": str(i),
                "title": "Python Developer",
                "company": "BigCo",
                "description": long_desc,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            for i in range(250)
        ]

        batch_1 = BatchSkillExtraction(
            items=[PostingSkillItem(posting_index=i, skills=["Python"]) for i in range(MAX_BATCH_SIZE)]
        )
        batch_2 = BatchSkillExtraction(
            items=[PostingSkillItem(posting_index=i, skills=["Python"]) for i in range(50)]
        )
        mock_llm = _mock_skill_llm([batch_1, batch_2])

        with patch("app.nodes.analysis.get_llm", return_value=mock_llm):
            result = analysis_node({"unique_postings": postings})

        structured = mock_llm.with_structured_output.return_value
        self.assertEqual(structured.invoke.call_count, 2)

        first_prompt = structured.invoke.call_args_list[0].args[0][1][1]
        first_line = first_prompt.splitlines()[0]
        desc_part = first_line.split("Description: ", 1)[1]
        self.assertLessEqual(len(desc_part), MAX_DESCRIPTION_CHARS)

        self.assertEqual(result["demand_analysis"]["postings_count"], 250)
        self.assertEqual(result["demand_analysis"]["confidence"], "high")
        self.assertEqual(result["skills_analysis"]["top_items"][0]["count"], 250)
        self.assertEqual(result["skills_analysis"]["top_items"][0]["percentage"], 100.0)

    def test_low_volume_confidence_and_recent_postings(self) -> None:
        """Low posting volume receives low confidence with supporting count and reason."""
        now = datetime.now(timezone.utc)
        postings = [
            {
                "job_id": "1",
                "title": "Rust Compiler Engineer",
                "created_at": (now - timedelta(days=2)).isoformat(),
            },
            {
                "job_id": "2",
                "title": "Rust Systems Engineer",
                "created_at": (now - timedelta(days=30)).isoformat(),
            },
        ]
        mock_llm = _mock_skill_llm([BatchSkillExtraction(items=[])])
        with patch("app.nodes.analysis.get_llm", return_value=mock_llm):
            result = analysis_node({"unique_postings": postings})

        demand = result["demand_analysis"]
        self.assertEqual(demand["postings_count"], 2)
        self.assertEqual(demand["metrics"]["recent_postings"], 1)
        self.assertEqual(demand["confidence"], "low")
        self.assertIn("2", demand["confidence_reason"])

    def test_timestamp_completeness_reduces_demand_confidence(self) -> None:
        """Missing created_at timestamps reduce demand confidence even for >=20 postings."""
        postings = [{"job_id": str(i), "title": "Engineer"} for i in range(25)]
        mock_llm = _mock_skill_llm([BatchSkillExtraction(items=[])])
        with patch("app.nodes.analysis.get_llm", return_value=mock_llm):
            result = analysis_node({"unique_postings": postings})

        demand = result["demand_analysis"]
        self.assertEqual(demand["postings_count"], 25)
        self.assertEqual(demand["confidence"], "low")
        self.assertIn("0%", demand["confidence_reason"])

    def test_future_dated_postings_not_counted_as_recent(self) -> None:
        """Postings with created_at in the future are excluded from recent_postings."""
        now = datetime.now(timezone.utc)
        postings = [
            {
                "job_id": "1",
                "title": "Engineer",
                "created_at": (now - timedelta(days=3)).isoformat(),
            },
            {
                "job_id": "2",
                "title": "Engineer",
                "created_at": (now + timedelta(days=5)).isoformat(),
            },
        ]
        mock_llm = _mock_skill_llm([BatchSkillExtraction(items=[])])
        with patch("app.nodes.analysis.get_llm", return_value=mock_llm):
            result = analysis_node({"unique_postings": postings})

        demand = result["demand_analysis"]
        self.assertEqual(demand["metrics"]["dated_postings"], 2)
        self.assertEqual(demand["metrics"]["recent_postings"], 1)

    def test_empty_postings_handled_gracefully(self) -> None:
        """Empty postings produce zeroed/empty analyses with low confidence."""
        result = analysis_node({"unique_postings": []})
        self.assertEqual(result["demand_analysis"]["postings_count"], 0)
        self.assertEqual(result["demand_analysis"]["confidence"], "low")
        self.assertEqual(result["salary_analysis"]["sample_size"], 0)
        self.assertIsNone(result["salary_analysis"]["min_salary"])
        self.assertEqual(result["skills_analysis"]["top_items"], [])
        self.assertEqual(result["top_employers"], [])

    def test_gemini_api_failure_handled_gracefully(self) -> None:
        """Gemini failure during skills extraction records safe error without fabrication."""
        postings = [
            {
                "job_id": "1",
                "title": "Backend Engineer",
                "company": "Acme",
                "description": "Python and SQL.",
            }
        ]
        with patch(
            "app.nodes.analysis.get_llm",
            side_effect=RuntimeError("API error with secret_key_999"),
        ):
            result = analysis_node({"unique_postings": postings})

        self.assertEqual(len(result["errors"]), 1)
        self.assertNotIn("secret_key_999", result["errors"][0])
        top_skills = {item["skill"] for item in result["skills_analysis"]["top_items"]}
        self.assertEqual(top_skills, {"Python", "SQL"})
        self.assertEqual(result["skills_analysis"]["confidence"], "low")
        self.assertEqual(result["demand_analysis"]["postings_count"], 1)
        self.assertEqual(result["top_employers"][0]["company"], "Acme")

    def test_deterministic_skills_fallback_on_quota_exhaustion(self) -> None:
        """Quota exhaustion triggers deterministic alias/boundary extraction with low confidence."""
        postings = [
            {
                "job_id": "1",
                "title": "Senior Data Scientist",
                "description": "Python, TensorFlow, PyTorch, Machine Learning, SQL, Postgres, PostgreSQL.",
            },
            {
                "job_id": "2",
                "title": "BI Analyst",
                "description": "PowerBI, Tableau, MS Excel, MySQL, AWS, Azure.",
            },
            {
                "job_id": "3",
                "title": "Fullstack Engineer",
                "description": "JavaScript, TypeScript, ReactJS, Next.js, Node.js, MongoDB, Docker, k8s, Git.",
            },
            {
                "job_id": "4",
                "title": "Java Engineer",
                "description": "Core Java microservices with SQL.",
            },
        ]
        with patch("app.nodes.analysis.get_llm") as mock_get_llm:
            result = analysis_node(
                {
                    "unique_postings": postings,
                    "errors": ["Intake LLM error (quota exhausted: RuntimeError)."],
                }
            )

        mock_get_llm.assert_not_called()
        skills = result["skills_analysis"]
        self.assertEqual(skills["confidence"], "low")
        top_items = {item["skill"]: item["count"] for item in skills["top_items"]}

        # Aliases merged and counted at most once per posting
        self.assertEqual(top_items["PostgreSQL"], 1)
        self.assertEqual(top_items["Power BI"], 1)
        self.assertEqual(top_items["Excel"], 1)
        self.assertEqual(top_items["React"], 1)
        self.assertEqual(top_items["Kubernetes"], 1)
        self.assertEqual(top_items["SQL"], 2)

        # Word boundary: Java only matched posting 4, not posting 3's JavaScript
        self.assertEqual(top_items["Java"], 1)
        self.assertEqual(top_items["JavaScript"], 1)

        # Other required skills present
        for expected in (
            "Python",
            "TypeScript",
            "Next.js",
            "Node.js",
            "MySQL",
            "MongoDB",
            "AWS",
            "Azure",
            "Docker",
            "Git",
            "Tableau",
            "TensorFlow",
            "PyTorch",
            "Machine Learning",
        ):
            self.assertIn(expected, top_items, msg=f"Missing {expected}")

    def test_deterministic_skills_empty_descriptions_never_fabricates(self) -> None:
        """Empty descriptions produce zero skills without fabrication."""
        postings = [
            {"job_id": "1", "title": "Engineer", "description": ""},
            {"job_id": "2", "title": "Analyst", "description": None},
        ]
        with patch("app.nodes.analysis.get_llm", side_effect=RuntimeError("offline")):
            result = analysis_node({"unique_postings": postings})

        self.assertEqual(result["skills_analysis"]["top_items"], [])
        self.assertEqual(result["skills_analysis"]["postings_count"], 0)
        self.assertEqual(result["skills_analysis"]["confidence"], "low")

    def test_explicit_and_ambiguous_salary_period_detection(self) -> None:
        """Recognizes annual, monthly, and hourly indicators; treats conflicts as unknown."""
        postings = [
            {"job_id": "1", "title": "Dev", "description": "$120,000 per year", "salary_min": 120000, "salary_max": 120000, "salary_currency": "USD"},
            {"job_id": "2", "title": "Dev", "description": "Paid annually", "salary_min": 130000, "salary_max": 130000, "salary_currency": "USD"},
            {"job_id": "3", "title": "Dev", "description": "$140,000/yr p.a.", "salary_min": 140000, "salary_max": 140000, "salary_currency": "USD"},
            {"job_id": "4", "title": "Dev", "description": "$8,000/mo", "salary_min": 8000, "salary_max": 8000, "salary_currency": "USD"},
            {"job_id": "5", "title": "Dev", "description": "$9,000 monthly /month", "salary_min": 9000, "salary_max": 9000, "salary_currency": "USD"},
            {"job_id": "6", "title": "Dev", "description": "$60/hr", "salary_min": 60, "salary_max": 60, "salary_currency": "USD"},
            {"job_id": "7", "title": "Dev", "description": "$70 per hour", "salary_min": 70, "salary_max": 70, "salary_currency": "USD"},
            {"job_id": "8", "title": "Dev", "description": "Hourly or yearly depending on contract", "salary_min": 100, "salary_max": 100, "salary_currency": "USD"},
        ]
        mock_llm = _mock_skill_llm([BatchSkillExtraction(items=[])])
        with patch("app.nodes.analysis.get_llm", return_value=mock_llm):
            result = analysis_node({"unique_postings": postings})

        groups = {
            (g["currency"], g["salary_period"]): g
            for g in result["salary_analysis"]["salary_groups"]
        }
        self.assertEqual(groups[("USD", "yearly")]["sample_size"], 3)
        self.assertEqual(groups[("USD", "yearly")]["median_salary"], 130000.0)
        self.assertEqual(groups[("USD", "monthly")]["sample_size"], 2)
        self.assertEqual(groups[("USD", "monthly")]["median_salary"], 8500.0)
        self.assertEqual(groups[("USD", "hourly")]["sample_size"], 2)
        self.assertEqual(groups[("USD", "hourly")]["median_salary"], 65.0)
        self.assertEqual(groups[("USD", "unknown")]["sample_size"], 1)
        self.assertTrue(any("100.0%" in n for n in result["salary_analysis"]["notes"]))


if __name__ == "__main__":
    unittest.main()
