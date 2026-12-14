"""Shared configuration helper reading from environment variables and Streamlit secrets."""

from collections.abc import Mapping
import os
from typing import Any, Optional

from dotenv import load_dotenv


def _read_streamlit_secret(key: str) -> Optional[str]:
    """Safely read a string value from `streamlit.secrets` if available."""
    try:
        import streamlit as st
    except ImportError:
        return None

    try:
        secrets = getattr(st, "secrets", None)
        if secrets is None:
            return None
        value: Any = None
        if key in secrets:
            value = secrets[key]
        else:
            for section in secrets.values():
                if isinstance(section, Mapping) and key in section:
                    value = section[key]
                    break
        if value is None:
            return None
    except Exception:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def get_config_value(key: str, default: Optional[str] = None) -> Optional[str]:
    """Retrieve a configuration value from `.env`/environment first, then `st.secrets`.

    Args:
        key: Configuration key name (e.g., `"GOOGLE_API_KEY"`).
        default: Fallback value when the key is missing or empty in both sources.

    Returns:
        Trimmed string value if found and non-empty, otherwise `default`.
    """
    load_dotenv()

    env_val = (os.getenv(key) or "").strip()
    if env_val:
        return env_val

    secret_val = _read_streamlit_secret(key)
    if secret_val:
        return secret_val

    return default
