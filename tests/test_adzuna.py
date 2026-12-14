"""Unit tests for Adzuna Jobs API tool using mocked HTTP responses."""

import os
import unittest
from unittest.mock import MagicMock, patch

import httpx

from app.tools import fetch_adzuna_jobs, parse_adzuna_posting, search_adzuna_jobs


class TestAdzunaTool(unittest.TestCase):
    """Test Adzuna API integration without making real network calls."""

    def setUp(self) -> None:
        self.env_patch = patch.dict(
            os.environ,
            {
                "ADZUNA_APP_ID": "secret_app_id_123",
                "ADZUNA_APP_KEY": "secret_app_key_456",
                "ADZUNA_COUNTRY": "in",
            },
            clear=False,
        )
        self.env_patch.start()

    def tearDown(self) -> None:
        self.env_patch.stop()

    def test_successful_search_and_posting_parsing(self) -> None:
        """Parses real-shaped Adzuna JSON into JobPosting fields."""
        mock_payload = {
            "count": 42,
            "results": [
                {
                    "id": "998877",
                    "title": "Senior Python Engineer (Hybrid)",
                    "company": {"display_name": "Joveo"},
                    "location": {"display_name": "Bengaluru, Karnataka"},
                    "salary_min": 2000000,
                    "salary_max": 3200000,
                    "created": "2026-12-01T10:00:00Z",
                    "description": "Build scalable backend services in Python.",
                    "redirect_url": "https://www.adzuna.in/jobs/details/998877",
                }
            ],
        }

        mock_response = MagicMock()
        mock_response.json.return_value = mock_payload
        mock_response.raise_for_status.return_value = None

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.get.return_value = mock_response

        with patch("app.tools.adzuna.httpx.Client", return_value=mock_client):
            result = fetch_adzuna_jobs(
                role="Python Engineer",
                location="Bengaluru",
                results_per_page=10,
                page=2,
                country="in",
            )

        self.assertEqual(result["status"], "ok")
        self.assertIsNone(result["error"])
        self.assertEqual(result["total_results"], 42)
        self.assertEqual(result["page"], 2)
        self.assertEqual(result["country"], "in")
        self.assertEqual(len(result["postings"]), 1)

        posting = result["postings"][0]
        self.assertEqual(posting["job_id"], "998877")
        self.assertEqual(posting["title"], "Senior Python Engineer (Hybrid)")
        self.assertEqual(posting["company"], "Joveo")
        self.assertEqual(posting["location"], "Bengaluru, Karnataka")
        self.assertEqual(posting["work_mode"], "hybrid")
        self.assertEqual(posting["salary_min"], 2000000.0)
        self.assertEqual(posting["salary_max"], 3200000.0)
        self.assertEqual(posting["salary_currency"], "INR")
        self.assertEqual(posting["created_at"], "2026-12-01T10:00:00Z")
        self.assertEqual(posting["skills"], [])
        self.assertEqual(posting["url"], "https://www.adzuna.in/jobs/details/998877")

        mock_client.get.assert_called_once()
        called_url = mock_client.get.call_args.args[0]
        called_params = mock_client.get.call_args.kwargs["params"]
        self.assertEqual(
            called_url, "https://api.adzuna.com/v1/api/jobs/in/search/2"
        )
        self.assertEqual(called_params["what"], "Python Engineer")
        self.assertEqual(called_params["where"], "Bengaluru")
        self.assertEqual(called_params["results_per_page"], 10)

    def test_missing_fields_handled_safely(self) -> None:
        """Missing optional fields resolve to None or [] without fabrication."""
        posting = parse_adzuna_posting({"id": 123, "title": "Backend Developer"}, "in")
        self.assertEqual(posting["job_id"], "123")
        self.assertEqual(posting["title"], "Backend Developer")
        self.assertIsNone(posting["company"])
        self.assertIsNone(posting["location"])
        self.assertIsNone(posting["work_mode"])
        self.assertIsNone(posting["salary_min"])
        self.assertIsNone(posting["salary_max"])
        self.assertIsNone(posting["salary_currency"])
        self.assertIsNone(posting["created_at"])
        self.assertIsNone(posting["description"])
        self.assertEqual(posting["skills"], [])
        self.assertIsNone(posting["url"])

    def test_missing_credentials_returns_error(self) -> None:
        """Missing credentials fail gracefully without making HTTP calls."""
        with (
            patch("app.config.load_dotenv"),
            patch.dict(os.environ, {"ADZUNA_APP_ID": "", "ADZUNA_APP_KEY": ""}),
        ):
            result = fetch_adzuna_jobs(role="Data Engineer")
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["postings"], [])
        self.assertIn("Missing Adzuna API credentials", result["error"])

    def test_http_401_and_429_hide_credentials(self) -> None:
        """Auth and rate-limit errors are handled without exposing secrets."""
        for status_code, expected_fragment in [
            (401, "authentication failed"),
            (429, "rate limit exceeded"),
        ]:
            request = httpx.Request(
                "GET",
                "https://api.adzuna.com/v1/api/jobs/in/search/1?app_id=secret_app_id_123&app_key=secret_app_key_456",
            )
            response = httpx.Response(status_code=status_code, request=request)
            http_err = httpx.HTTPStatusError(
                "HTTP error", request=request, response=response
            )

            mock_client = MagicMock()
            mock_client.__enter__.return_value = mock_client
            mock_client.get.return_value = MagicMock(
                raise_for_status=MagicMock(side_effect=http_err)
            )

            with patch("app.tools.adzuna.httpx.Client", return_value=mock_client):
                result = fetch_adzuna_jobs(role="ML Engineer")

            self.assertEqual(result["status"], "error")
            self.assertIn(expected_fragment, result["error"])
            self.assertNotIn("secret_app_id_123", result["error"])
            self.assertNotIn("secret_app_key_456", result["error"])

    def test_timeout_and_network_error_hide_credentials(self) -> None:
        """Timeouts and network errors fail gracefully without leaking secrets."""
        for exc in (
            httpx.TimeoutException("timed out"),
            httpx.ConnectError("connection failed"),
        ):
            mock_client = MagicMock()
            mock_client.__enter__.return_value = mock_client
            mock_client.get.side_effect = exc

            with patch("app.tools.adzuna.httpx.Client", return_value=mock_client):
                result = fetch_adzuna_jobs(role="DevOps Engineer")

            self.assertEqual(result["status"], "error")
            self.assertEqual(result["postings"], [])
            self.assertNotIn("secret_app_id_123", result["error"])
            self.assertNotIn("secret_app_key_456", result["error"])

    def test_langchain_tool_invocation(self) -> None:
        """@tool-decorated search_adzuna_jobs can be invoked via LangChain."""
        mock_response = MagicMock()
        mock_response.json.return_value = {"count": 0, "results": []}
        mock_response.raise_for_status.return_value = None

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.get.return_value = mock_response

        with patch("app.tools.adzuna.httpx.Client", return_value=mock_client):
            result = search_adzuna_jobs.invoke(
                {"role": "Product Manager", "location": "Mumbai", "page": 1}
            )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["postings"], [])

    def test_invalid_inputs_return_structured_errors(self) -> None:
        """Invalid page, results_per_page, timeout, role, and country return errors."""
        invalid_cases = [
            {"role": "Engineer", "page": 0},
            {"role": "Engineer", "page": "abc"},
            {"role": "Engineer", "page": True},
            {"role": "Engineer", "results_per_page": 0},
            {"role": "Engineer", "results_per_page": "xyz"},
            {"role": "Engineer", "timeout": 0},
            {"role": "Engineer", "timeout": "fast"},
            {"role": "Engineer", "country": "123"},
            {"role": "   "},
        ]
        for kwargs in invalid_cases:
            with patch("app.tools.adzuna.httpx.Client") as mock_client_cls:
                result = fetch_adzuna_jobs(**kwargs)
                mock_client_cls.assert_not_called()
            self.assertEqual(result["status"], "error", msg=f"Failed for {kwargs}")
            self.assertEqual(result["postings"], [])
            self.assertIsNotNone(result["error"])

    def test_malformed_json_structures_handled_gracefully(self) -> None:
        """Non-dict JSON root and non-list results field return structured errors."""
        for bad_payload in (["not", "a", "dict"], {"count": 5, "results": "bad"}):
            mock_response = MagicMock()
            mock_response.json.return_value = bad_payload
            mock_response.raise_for_status.return_value = None

            mock_client = MagicMock()
            mock_client.__enter__.return_value = mock_client
            mock_client.get.return_value = mock_response

            with patch("app.tools.adzuna.httpx.Client", return_value=mock_client):
                result = fetch_adzuna_jobs(role="Backend Engineer")

            self.assertEqual(result["status"], "error")
            self.assertEqual(result["postings"], [])
            self.assertIn("Malformed response", result["error"])

    def test_invalid_count_and_malformed_individual_records(self) -> None:
        """Invalid count falls back to parsed posting count; non-dict items are skipped."""
        for bad_count in ("not-a-number", -5, True):
            mock_payload = {
                "count": bad_count,
                "results": [
                    "malformed-string-record",
                    12345,
                    None,
                    {"id": "101", "title": "Platform Engineer"},
                ],
            }
            mock_response = MagicMock()
            mock_response.json.return_value = mock_payload
            mock_response.raise_for_status.return_value = None

            mock_client = MagicMock()
            mock_client.__enter__.return_value = mock_client
            mock_client.get.return_value = mock_response

            with patch("app.tools.adzuna.httpx.Client", return_value=mock_client):
                result = fetch_adzuna_jobs(role="Platform Engineer")

            self.assertEqual(result["status"], "ok")
            self.assertEqual(len(result["postings"]), 1)
            self.assertEqual(result["postings"][0]["job_id"], "101")
            self.assertEqual(result["total_results"], 1)

    def test_fetch_adzuna_jobs_reads_from_mocked_streamlit_secrets(self) -> None:
        """fetch_adzuna_jobs() reads credentials from st.secrets when env vars are absent."""
        import sys
        import types

        fake_st = types.SimpleNamespace(
            secrets={
                "ADZUNA_APP_ID": "st-id-999",
                "ADZUNA_APP_KEY": "st-key-999",
                "ADZUNA_COUNTRY": "us",
            }
        )
        mock_response = MagicMock()
        mock_response.json.return_value = {"count": 0, "results": []}
        mock_response.raise_for_status.return_value = None

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.get.return_value = mock_response

        with (
            patch("app.config.load_dotenv"),
            patch.dict(
                os.environ,
                {"ADZUNA_APP_ID": "", "ADZUNA_APP_KEY": "", "ADZUNA_COUNTRY": ""},
                clear=False,
            ),
            patch.dict(sys.modules, {"streamlit": fake_st}),
            patch("app.tools.adzuna.httpx.Client", return_value=mock_client),
        ):
            result = fetch_adzuna_jobs(role="Software Engineer")

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["country"], "us")
        called_url = mock_client.get.call_args.args[0]
        called_params = mock_client.get.call_args.kwargs["params"]
        self.assertEqual(called_url, "https://api.adzuna.com/v1/api/jobs/us/search/1")
        self.assertEqual(called_params["app_id"], "st-id-999")
        self.assertEqual(called_params["app_key"], "st-key-999")


if __name__ == "__main__":
    unittest.main()
