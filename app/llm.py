"""Gemini LLM configuration and tool-binding helpers."""

import os
from typing import Any, Optional, Sequence

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from app.tools.adzuna import search_adzuna_jobs

DEFAULT_GEMINI_MODEL = "gemini-3.7-flash"
DEFAULT_TEMPERATURE = 0.2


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
    load_dotenv()

    api_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise ValueError(
            "Missing GOOGLE_API_KEY environment variable. "
            "Set it in .env before invoking the Gemini LLM."
        )

    resolved_model = (
        (model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
        or DEFAULT_GEMINI_MODEL
    )

    return ChatGoogleGenerativeAI(
        model=resolved_model,
        temperature=temperature,
        google_api_key=api_key,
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
