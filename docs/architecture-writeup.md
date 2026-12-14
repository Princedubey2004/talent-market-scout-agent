# Talent Market Scout Agent — Architecture Write-Up

## 1. Project Overview

The **Talent Market Scout Agent** is an AI-powered talent market research assistant built with LangGraph, LangChain, Gemini (`gemini-3.7-flash`), the Adzuna Jobs API, Pydantic, and Streamlit. Given a natural-language hiring request, it clarifies ambiguous scope, plans job-board queries, fetches live postings, analyzes demand, compensation, skills, and top employers, and produces a validated JSON and Markdown market brief without fabricating market data.

## 2. Architecture and State

The workflow is orchestrated via a LangGraph `StateGraph(TalentMarketScoutState)` in `app/graph.py` compiled with a `MemorySaver` checkpointer:

`START → intake_node → [conditional] → planning_node → fetching_node (bounded retry loop) → analysis_node → reporting_node → END`

`TalentMarketScoutState` (`TypedDict(total=False)` in `app/state.py`) stores hiring request fields (`role`, `location`, `seniority`, `work_mode`, `currency`), clarification state, search plan parameters, raw/unique `JobPosting` lists, analysis outputs (`demand_analysis`, `salary_analysis`, `skills_analysis`, `top_employers`), final outputs (`market_brief`, `report_json`, `report_markdown`, `hiring_outlook`), and audit trails (`questions_asked`, `assumptions`, `run_notes`, `errors`). Conditional edges (`route_after_intake` and `route_after_fetching`) govern clarification routing and bounded fetch retries.

## 3. Human-in-the-Loop

When `intake_node` detects missing or overly broad parameters (e.g., `"Engineering"` or `"Engineer"` without a specialization), `route_after_intake` routes to `clarification_node`. The node generates 1–3 targeted questions and pauses execution via LangGraph `interrupt()`. The Streamlit frontend (`frontend/streamlit_app.py`) stores the session's `thread_id` (`build_thread_config()`) in `st.session_state`, renders the questions, and resumes the exact same checkpointed thread with `Command(resume=answers)`. Dictionary and ordered-list answers are mapped back into state fields before proceeding to `planning_node`.

## 4. Job Search and Tool Calling

The Adzuna Jobs API (`https://api.adzuna.com/v1/api/jobs/{country}/search/{page}`) is wrapped as a LangChain `@tool` (`search_adzuna_jobs` in `app/tools/adzuna.py`) using `httpx` and bound to Gemini via `get_llm_with_tools()` (`llm.bind_tools([search_adzuna_jobs])` in `app/llm.py`). `fetching_node` resolves the Adzuna country code from the target location (e.g., India → `in`, Texas/US → `us`), invokes the tool-bound LLM on attempt 1 to emit `search_adzuna_jobs` calls, deduplicates results by `job_id` (with a `(title, company, location, url)` fallback), and caps retries at `MAX_FETCH_RETRIES = 2` with broadened queries executed directly on retry to conserve Gemini quota.

## 5. Market Analysis and Output

`analysis_node` (`app/nodes/analysis.py`) computes demand and 14-day recency (`cutoff <= created_at <= now`), independent salary statistics (`min`, `p25`, `median`, `mean`, `p75`, `max`) grouped strictly by `(currency, salary_period)` without currency conversion or period mixing, top employers, and batch-extracted skills (`MAX_BATCH_SIZE = 200`, 500-char description truncation) with alias merging, boundary-safe posting-evidence checks, and deterministic keyword/alias fallback (`confidence="low"` when deterministic-only). Confidence (`high`, `medium`, `low`) reflects sample size and data completeness. `reporting_node` validates the brief against `MarketBriefModel` (`app/schemas/report.py`), assigns `HiringOutlook` (`Favourable`, `Competitive`, `Hard to fill`), and emits `report_json` and `report_markdown`.

## 6. Failure Handling

- **Adzuna & Network Errors:** HTTP 401/403, HTTP 429 rate limits, timeouts, and malformed JSON return structured error payloads without exposing credentials or full request URLs. Previously fetched valid postings are preserved across retries.
- **LLM Rate Limits, Quota & Tool-Call Fallbacks:** `invoke_with_retry()` applies exponential backoff on transient `429` errors and stops immediately without retrying when quota is exhausted (`has_quota_exhausted()`). When Gemini fails or quota is exhausted, deterministic fallbacks handle intake parsing, search planning, direct `search_adzuna_jobs` calls, keyword/alias skill extraction, and `MarketBriefModel` report generation.
- **Missing/Low-Volume Data:** Missing salaries, missing company names, low-volume searches, and empty results are handled without fabrication (`sample_size=0`, `Hard to fill` outlook, and `low` confidence).

## 7. Testing and Sample Runs

The full suite (`python -m unittest discover -s tests -v`) passes **78 tests** using mocked Gemini and Adzuna responses (zero live API calls in tests). Two live end-to-end sample runs are recorded under `samples/`:

- **Clear Request (`samples/clear_request/`):** *"Find recent Data Analyst job opportunities in Bangalore, India. Focus on entry-level and junior roles."* — skipped clarification, Gemini handled intake and planning, fetched **25 unique** postings (`in`), `5` recent, `0.0%` salary disclosure, `Hiring Outlook: Competitive`, with deterministic fallback for skills extraction and reporting due to Gemini quota exhaustion.
- **Ambiguous Request (`samples/ambiguous_request/`):** *"Find engineering jobs in Texas."* — triggered `interrupt()` with 3 questions, resumed on the same `thread_id` (`Civil Engineer`, `Entry-level / Junior`, `Onsite`), fetched **20 unique** postings (`us`), `Hiring Outlook: Competitive`, with deterministic fallback due to Gemini quota exhaustion.

## 8. Limitations and Future Improvements

- **In-Memory Checkpointer:** `MemorySaver` does not persist threads across server restarts; production deployments should use a persistent checkpointer (e.g., Postgres/SQLite).
- **Currency & Period Inference:** Salary currency is inferred from the Adzuna country code, and pay periods depend on text heuristics when not explicitly structured.
- **Next Steps:** Add persistent checkpointing, async/streaming node execution in Streamlit, and multi-page pagination beyond `MAX_RESULTS_PER_PAGE = 50` when larger samples are requested.
