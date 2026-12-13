# Talent Market Scout Agent

AI engineering assessment project for **Joveo**.

## Overview

Talent Market Scout Agent is an AI-powered talent market research assistant built with LangGraph, LangChain, Gemini API, Adzuna Jobs API, Pydantic, and Streamlit.

> **Status:** Project foundation initialized. Agent logic and UI components are pending implementation.

## Tech Stack

- **Language:** Python
- **Orchestration:** LangGraph, LangChain
- **LLM:** Gemini API (`langchain-google-genai` / `google-genai`)
- **Validation:** Pydantic
- **Jobs Data:** Adzuna Jobs API
- **Frontend:** Streamlit

## Project Structure

```text
.
├── app/
│   ├── main.py
│   ├── graph.py
│   ├── state.py
│   ├── nodes/
│   ├── tools/
│   ├── schemas/
│   └── utils/
├── frontend/
│   └── streamlit_app.py
├── samples/
│   ├── clear_request/
│   └── ambiguous_request/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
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
   Fill in your `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` in `.env`.

## Running the Application

*To be documented once the agent workflow and Streamlit frontend are implemented.*
