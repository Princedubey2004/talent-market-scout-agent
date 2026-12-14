"""Unit tests for shared config helper (env vars + Streamlit secrets fallback)."""

import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from app.config import get_config_value


class _BrokenSecrets:
    """Simulate Streamlit secrets raising an exception when secrets.toml is absent."""

    def __contains__(self, key: str) -> bool:
        raise FileNotFoundError("No secrets file found")

    def __getitem__(self, key: str) -> str:
        raise FileNotFoundError("No secrets file found")


class TestConfigHelper(unittest.TestCase):
    """Test env-first and Streamlit-secrets fallback behavior."""

    def test_env_var_takes_precedence_over_streamlit_secrets(self) -> None:
        """Environment variable wins even when st.secrets also defines the key."""
        fake_st = types.SimpleNamespace(secrets={"GOOGLE_API_KEY": "from-st-secrets"})
        with (
            patch("app.config.load_dotenv"),
            patch.dict(os.environ, {"GOOGLE_API_KEY": "from-env"}, clear=False),
            patch.dict(sys.modules, {"streamlit": fake_st}),
        ):
            val = get_config_value("GOOGLE_API_KEY")

        self.assertEqual(val, "from-env")

    def test_falls_back_to_streamlit_secrets_when_env_missing(self) -> None:
        """Reads from st.secrets when environment variable is missing or blank."""
        fake_st = types.SimpleNamespace(
            secrets={
                "GOOGLE_API_KEY": "  st-google-key  ",
                "GEMINI_MODEL": "gemini-3.7-flash",
                "ADZUNA_APP_ID": "st-app-id",
                "ADZUNA_APP_KEY": "st-app-key",
                "ADZUNA_COUNTRY": "us",
            }
        )
        with (
            patch("app.config.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "GOOGLE_API_KEY": "",
                    "GEMINI_MODEL": "",
                    "ADZUNA_APP_ID": "",
                    "ADZUNA_APP_KEY": "",
                    "ADZUNA_COUNTRY": "",
                },
                clear=False,
            ),
            patch.dict(sys.modules, {"streamlit": fake_st}),
        ):
            self.assertEqual(get_config_value("GOOGLE_API_KEY"), "st-google-key")
            self.assertEqual(get_config_value("GEMINI_MODEL"), "gemini-3.7-flash")
            self.assertEqual(get_config_value("ADZUNA_APP_ID"), "st-app-id")
            self.assertEqual(get_config_value("ADZUNA_APP_KEY"), "st-app-key")
            self.assertEqual(get_config_value("ADZUNA_COUNTRY"), "us")

    def test_missing_secret_and_broken_secrets_return_default(self) -> None:
        """Missing keys or st.secrets exceptions safely return the default value."""
        fake_st = types.SimpleNamespace(secrets=_BrokenSecrets())
        with (
            patch("app.config.load_dotenv"),
            patch.dict(os.environ, {"NON_EXISTENT_KEY": ""}, clear=False),
            patch.dict(sys.modules, {"streamlit": fake_st}),
        ):
            self.assertIsNone(get_config_value("NON_EXISTENT_KEY"))
            self.assertEqual(get_config_value("NON_EXISTENT_KEY", "fallback"), "fallback")

    def test_llm_and_adzuna_use_streamlit_secrets_fallback(self) -> None:
        """get_llm() and fetch_adzuna_jobs() work when credentials come from st.secrets."""
        fake_st = types.SimpleNamespace(
            secrets={
                "GOOGLE_API_KEY": "st-gemini-key",
                "GEMINI_MODEL": "gemini-3.7-flash",
                "ADZUNA_APP_ID": "st-adzuna-id",
                "ADZUNA_APP_KEY": "st-adzuna-key",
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
                {
                    "GOOGLE_API_KEY": "",
                    "GEMINI_MODEL": "",
                    "ADZUNA_APP_ID": "",
                    "ADZUNA_APP_KEY": "",
                    "ADZUNA_COUNTRY": "",
                },
                clear=False,
            ),
            patch.dict(sys.modules, {"streamlit": fake_st}),
            patch("app.llm.ChatGoogleGenerativeAI") as mock_llm_cls,
            patch("app.tools.adzuna.httpx.Client", return_value=mock_client),
        ):
            from app.llm import get_llm
            from app.tools.adzuna import fetch_adzuna_jobs

            get_llm()
            mock_llm_cls.assert_called_once_with(
                model="gemini-3.7-flash",
                temperature=0.2,
                google_api_key="st-gemini-key",
                timeout=20.0,
                max_retries=1,
            )

            res = fetch_adzuna_jobs(role="Software Engineer")
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["country"], "us")
            called_params = mock_client.get.call_args.kwargs["params"]
            self.assertEqual(called_params["app_id"], "st-adzuna-id")
            self.assertEqual(called_params["app_key"], "st-adzuna-key")


if __name__ == "__main__":
    unittest.main()
