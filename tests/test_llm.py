"""Unit tests for Gemini LLM configuration and tool binding using mocks."""

import importlib
import os
import unittest
from unittest.mock import MagicMock, patch

from app.tools.adzuna import search_adzuna_jobs


class TestGeminiLLM(unittest.TestCase):
    """Test app/llm.py without making real Gemini API calls."""

    def test_module_import_makes_no_api_calls(self) -> None:
        """Importing app.llm does not instantiate ChatGoogleGenerativeAI."""
        with patch("langchain_google_genai.ChatGoogleGenerativeAI") as mock_cls:
            import app.llm as llm_module

            importlib.reload(llm_module)
            mock_cls.assert_not_called()

    def test_get_llm_default_configuration(self) -> None:
        """get_llm uses gemini-3.7-flash and temperature 0.2 by default."""
        mock_instance = MagicMock()
        with (
            patch("app.config.load_dotenv"),
            patch.dict(
                os.environ,
                {"GOOGLE_API_KEY": "fake-key-for-test", "GEMINI_MODEL": ""},
                clear=False,
            ),
            patch(
                "app.llm.ChatGoogleGenerativeAI", return_value=mock_instance
            ) as mock_cls,
        ):
            from app.llm import get_llm

            result = get_llm()

        self.assertIs(result, mock_instance)
        mock_cls.assert_called_once_with(
            model="gemini-3.7-flash",
            temperature=0.2,
            google_api_key="fake-key-for-test",
            timeout=20.0,
            max_retries=1,
        )

    def test_get_llm_respects_gemini_model_env_var(self) -> None:
        """get_llm uses GEMINI_MODEL environment variable when configured."""
        mock_instance = MagicMock()
        with (
            patch("app.config.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "GOOGLE_API_KEY": "fake-key-for-test",
                    "GEMINI_MODEL": "gemini-2.5-pro",
                },
                clear=False,
            ),
            patch(
                "app.llm.ChatGoogleGenerativeAI", return_value=mock_instance
            ) as mock_cls,
        ):
            from app.llm import get_llm

            get_llm()

        mock_cls.assert_called_once_with(
            model="gemini-2.5-pro",
            temperature=0.2,
            google_api_key="fake-key-for-test",
            timeout=20.0,
            max_retries=1,
        )

    def test_missing_google_api_key_raises_clean_error(self) -> None:
        """Missing GOOGLE_API_KEY raises ValueError without leaking secrets."""
        with (
            patch("app.config.load_dotenv"),
            patch.dict(os.environ, {"GOOGLE_API_KEY": ""}, clear=False),
            patch("app.llm.ChatGoogleGenerativeAI") as mock_cls,
        ):
            from app.llm import get_llm

            with self.assertRaises(ValueError) as ctx:
                get_llm()

        mock_cls.assert_not_called()
        self.assertIn("GOOGLE_API_KEY", str(ctx.exception))

    def test_get_llm_with_tools_binds_adzuna_tool(self) -> None:
        """get_llm_with_tools binds search_adzuna_jobs via .bind_tools()."""
        mock_llm = MagicMock()
        mock_bound = MagicMock()
        mock_llm.bind_tools.return_value = mock_bound

        with (
            patch("app.config.load_dotenv"),
            patch.dict(
                os.environ,
                {"GOOGLE_API_KEY": "fake-key-for-test", "GEMINI_MODEL": ""},
                clear=False,
            ),
            patch("app.llm.ChatGoogleGenerativeAI", return_value=mock_llm),
        ):
            from app.llm import get_llm_with_tools

            result = get_llm_with_tools()

        self.assertIs(result, mock_bound)
        mock_llm.bind_tools.assert_called_once_with([search_adzuna_jobs])

    def test_invoke_with_retry_exponential_backoff_on_429(self) -> None:
        """Transient 429 errors retry with exponential backoff (1s, 2s) and succeed."""
        from app.llm import invoke_with_retry

        mock_runnable = MagicMock()
        mock_runnable.invoke.side_effect = [
            RuntimeError("HTTP 429 rate limit exceeded"),
            RuntimeError("Too Many Requests (429)"),
            "success_response",
        ]
        sleep_calls: list[float] = []

        result = invoke_with_retry(
            mock_runnable,
            [("human", "hello")],
            max_retries=2,
            base_delay=1.0,
            sleep_fn=sleep_calls.append,
        )

        self.assertEqual(result, "success_response")
        self.assertEqual(sleep_calls, [1.0, 2.0])
        self.assertEqual(mock_runnable.invoke.call_count, 3)

    def test_invoke_with_retry_stops_immediately_on_quota_exhausted(self) -> None:
        """Quota exhaustion does not retry repeatedly or sleep."""
        from app.llm import has_quota_exhausted, invoke_with_retry

        mock_runnable = MagicMock()
        mock_runnable.invoke.side_effect = RuntimeError(
            "429 RESOURCE_EXHAUSTED: You exceeded your current quota."
        )
        sleep_calls: list[float] = []

        with self.assertRaises(RuntimeError):
            invoke_with_retry(
                mock_runnable,
                [("human", "hello")],
                max_retries=2,
                base_delay=1.0,
                sleep_fn=sleep_calls.append,
            )

        self.assertEqual(mock_runnable.invoke.call_count, 1)
        self.assertEqual(sleep_calls, [])
        self.assertTrue(
            has_quota_exhausted(["Planning LLM error (quota exhausted: RuntimeError)."])
        )


if __name__ == "__main__":
    unittest.main()
