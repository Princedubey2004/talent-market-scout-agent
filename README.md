# Talent Market Scout Agent

AI engineering assessment project for **Joveo**.

## Live Demo

**[Open Talent Market Scout](https://talent-market-scout-agent-gp4g3vjxx8rlwbwbbktixz.streamlit.app/)**

Enter a hiring request, answer clarification questions when needed, and generate a structured market research report with live job demand, salary benchmarks, in-demand skills, and hiring outlook.

## Overview & Key Features

Talent Market Scout Agent is an AI-powered talent market research assistant built with LangGraph, LangChain, Gemini (`gemini-3.7-flash`), the Adzuna Jobs API, Pydantic, and Streamlit.

- **Structured Request Intake:** Extracts `role`, `location`, `seniority`, `work_mode`, and `currency` from natural-language hiring requests.
- **Human-in-the-Loop Clarification:** Pauses ambiguous or overly broad requests via LangGraph `interrupt()` and resumes the same checkpointed thread with `Command(resume=...)`.
- **Tool-Bound Live Job Fetching:** Binds `search_adzuna_jobs` (`@tool`) to Gemini via `.bind_tools()`, maps locations to Adzuna country codes (`in`, `us`, `gb`, etc.), deduplicates postings, and bounds retries to 2.
- **Evidence-Grounded Market Analysis:** Computes demand/recency trends, independent `(currency, salary_period)` salary statistics (`min`, `p25`, `median`, `mean`, `p75`, `max`), boundary-verified skill counts in batches of up to 200 postings, and top employers.
- **Validated Brief & Dashboard:** Outputs Pydantic-validated `MarketBriefModel` JSON and Markdown reports through an interactive Streamlit dashboard with one-click downloads.

## Architecture & LangGraph Workflow

The workflow is defined in [`app/graph.py`](app/graph.py) using `StateGraph(TalentMarketScoutState)` and compiled with `MemorySaver`:

```text
START
  └─▶ intake_node
        ├─ (is_request_clear=True)  ──────────────────────────────────────────▶ planning_node
        └─ (is_request_clear=False) ─▶ clarification_node ─(interrupt/resume)─▶ planning_node
                                                                                    │
                                                                                    ▼
                                                                              fetching_node ◀─┐ (retry_count < 2)
                                                                                    │         │
                                                                                    ├─────────┘
                                                                                    ▼ (sufficient or retry_count >= 2)
                                                                              analysis_node
                                                                                    │
                                                                                    ▼
                                                                             reporting_node ─▶ END
```

For a detailed one-page technical overview, see [`docs/architecture-writeup.md`](docs/architecture-writeup.md).

## Tech Stack

- **Language:** Python (macOS / Python 3.10+)
- **Orchestration:** LangGraph (`StateGraph`, `MemorySaver`, `interrupt`, `Command`), LangChain
- **LLM:** Gemini API (`langchain-google-genai`, `google-genai`, default `gemini-3.7-flash`)
- **Validation:** Pydantic v2
- **Jobs Data:** Adzuna Jobs API (`httpx`)
- **Frontend:** Streamlit

## Project Structure

```text
.
├── app/
│   ├── graph.py
│   ├── llm.py
│   ├── main.py
│   ├── state.py
│   ├── nodes/
│   │   ├── intake.py
│   │   ├── clarification.py
│   │   ├── planning.py
│   │   ├── fetching.py
│   │   ├── analysis.py
│   │   └── reporting.py
│   ├── schemas/
│   │   └── report.py
│   ├── tools/
│   │   └── adzuna.py
│   └── utils/
├── docs/
│   └── architecture-writeup.md
├── frontend/
│   └── streamlit_app.py
├── samples/
│   ├── clear_request/
│   ├── ambiguous_request/
│   └── archive/
├── tests/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Prerequisites

- macOS (or Linux/Windows) with **Python 3.10+**
- A **Google Gemini API key** (`GOOGLE_API_KEY`)
- **Adzuna Jobs API credentials** (`ADZUNA_APP_ID` and `ADZUNA_APP_KEY`)

## Installation & Environment Setup (macOS)

1. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Set the required variables in `.env`:
   - `GOOGLE_API_KEY`: Your Gemini API key.
   - `GEMINI_MODEL`: Gemini model to use (recommended default: `gemini-3.7-flash`).
   - `ADZUNA_APP_ID`: Your Adzuna application ID.
   - `ADZUNA_APP_KEY`: Your Adzuna application key.
   - `ADZUNA_COUNTRY`: Default Adzuna country code (e.g., `in` or `us`; overridden dynamically by recognized request locations).

## Running the Streamlit Application

```bash
streamlit run frontend/streamlit_app.py
```

The Streamlit frontend (`frontend/streamlit_app.py`) invokes the compiled `talent_market_scout_graph` directly without duplicating graph logic.

## Human-in-the-Loop Clarification

When a hiring request is missing `role` or `location`, or uses an overly broad title or category (e.g., `"Engineering"` or `"Engineer"`), `clarification_node` pauses execution with `interrupt()` and returns 1–3 targeted questions. The Streamlit UI stores the session's `thread_id` in `st.session_state["thread_config"]` and resumes the exact same checkpointed thread via `Command(resume=answers)` when you click **Submit Answers**.

## Running the Test Suite

```bash
python -m unittest discover -s tests -v
```

All **78** unit and integration tests use mocked Gemini and Adzuna responses and make zero live API calls.

## Sample Runs

Two live end-to-end sample runs are included under `samples/`:

- **[`samples/clear_request/`](samples/clear_request/README.md):** *"Find recent Data Analyst job opportunities in Bangalore, India. Focus on entry-level and junior roles."* (**25** unique postings, **5** recent, **0.0%** salary disclosure, `Competitive`; Gemini handled intake and planning, while deterministic fallback handled skills extraction and reporting due to Gemini quota exhaustion).
- **[`samples/ambiguous_request/`](samples/ambiguous_request/README.md):** *"Find engineering jobs in Texas."* (demonstrates `interrupt()` with 3 questions and same-thread `Command(resume=...)` with `Civil Engineer`, `Entry-level / Junior`, `Onsite`; **20** unique postings, `Competitive`; deterministic fallback used due to Gemini quota exhaustion).

## Limitations & Known Issues

- **In-Memory Checkpointing:** `MemorySaver` stores checkpoints in memory; restarting the Streamlit server clears active threads.
- **Model Sampling Warning:** `gemini-3.7-flash` uses fixed sampling defaults and emits a `UserWarning` from `langchain_google_genai` when `temperature=0.2` is passed.
- **Salary Inference & Pagination:** Salary currency is inferred from the Adzuna country code, pay periods rely on text heuristics when not explicit, and single-page Adzuna queries are capped at `MAX_RESULTS_PER_PAGE = 50`.
