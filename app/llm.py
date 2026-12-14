"""Gemini LLM configuration, tool-binding, and rate-limit retry helpers."""

import logging
import time
from typing import Any, Callable, Optional, Sequence

from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_config_value
from app.tools.adzuna import search_adzuna_jobs

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.7-flash"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_LLM_TIMEOUT_SECONDS = 20.0
DEFAULT_SDK_MAX_RETRIES = 1
DEFAULT_MAX_RATE_LIMIT_RETRIES = 2
DEFAULT_BACKOFF_BASE_SECONDS = 1.0

_QUOTA_EXHAUSTED_MARKERS = (
    "exceeded your current quota",
    "quota exhausted",
    "daily limit",
    "billing",
    "insufficient quota",
    "resource_exhausted",
)

_RATE_LIMIT_MARKERS = (
    "429",
    "rate limit",
    "too many requests",
    "ratelimit",
)


def is_quota_exhausted_error(exc: Exception) -> bool:
    """Return True when an exception indicates exhausted Gemini quota."""
    msg = str(exc).lower()
    name = type(exc).__name__.lower()
    if "quota" in name:
        return True
    return any(marker in msg for marker in _QUOTA_EXHAUSTED_MARKERS)


def is_rate_limit_error(exc: Exception) -> bool:
    """Return True for transient 429 rate-limit errors (excluding hard quota exhaustion)."""
    if is_quota_exhausted_error(exc):
        return False
    msg = str(exc).lower()
    name = type(exc).__name__.lower()
    return "ratelimit" in name or any(marker in msg for marker in _RATE_LIMIT_MARKERS)


def has_quota_exhausted(errors: Optional[Sequence[str]]) -> bool:
    """Return True if prior run errors already indicate Gemini quota exhaustion."""
    if not errors:
        return False
    return any("quota exhausted" in str(err).lower() for err in errors)


def invoke_with_retry(
    runnable: Any,
    messages: Any,
    max_retries: int = DEFAULT_MAX_RATE_LIMIT_RETRIES,
    base_delay: float = DEFAULT_BACKOFF_BASE_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Invoke a LangChain runnable with exponential backoff on transient 429 errors.

    Does not retry when quota is exhausted or on non-rate-limit errors.
    """
    attempt = 0
    while True:
        try:
            return runnable.invoke(messages)
        except Exception as exc:
            if is_quota_exhausted_error(exc):
                logger.warning("Gemini quota exhausted (%s); skipping retries.", type(exc).__name__)
                raise
            if is_rate_limit_error(exc) and attempt < max_retries:
                delay = base_delay * (2**attempt)
                logger.warning(
                    "Gemini rate limit hit (%s); retrying in %.1fs (attempt %d/%d).",
                    type(exc).__name__,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                sleep_fn(delay)
                attempt += 1
                continue
            raise


def get_llm(
    model: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
) -> ChatGoogleGenerativeAI:
    """Create and return a configured `ChatGoogleGenerativeAI` instance.

    Loads `GOOGLE_API_KEY` and optional `GEMINI_MODEL` from `.env` or
    environment variables without making any API call at import time.

    Args:
        model: Optional Gemini model name override. Defaults to `GEMINI_MODEL`
            env var or `"gemini-3.7-flash"`.
        temperature: Sampling temperature (default `0.2`).

    Returns:
        Configured `ChatGoogleGenerativeAI` chat model.

    Raises:
        ValueError: If `GOOGLE_API_KEY` is missing or empty.
    """
    api_key = get_config_value("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing GOOGLE_API_KEY environment variable or Streamlit secret. "
            "Set it in .env or st.secrets before invoking the Gemini LLM."
        )

    resolved_model = (
        (model or get_config_value("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
        or DEFAULT_GEMINI_MODEL
    )

    return ChatGoogleGenerativeAI(
        model=resolved_model,
        temperature=temperature,
        google_api_key=api_key,
        timeout=DEFAULT_LLM_TIMEOUT_SECONDS,
        max_retries=DEFAULT_SDK_MAX_RETRIES,
    )


def get_llm_with_tools(
    tools: Optional[Sequence[Any]] = None,
    model: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
) -> Any:
    """Return a Gemini chat model with LangChain tools bound via `.bind_tools()`.

    Defaults to binding `[search_adzuna_jobs]` when `tools` is not provided.

    Args:
        tools: Optional sequence of LangChain tools to bind.
        model: Optional Gemini model name override.
        temperature: Sampling temperature (default `0.2`).

    Returns:
        Runnable Gemini chat model with tools bound.
    """
    llm = get_llm(model=model, temperature=temperature)
    bound_tools = list(tools) if tools is not None else [search_adzuna_jobs]
    return llm.bind_tools(bound_tools)
