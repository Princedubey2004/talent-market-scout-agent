# Sample 1 — Clear Request

## Input

> Find recent Data Analyst job opportunities in Bangalore, India. Focus on entry-level and junior roles.

## Workflow Behavior

- `intake_node` extracted `role="Data Analyst"`, `location="Bangalore, India"`, `seniority="Entry-level / Junior"`, and marked `is_request_clear=True`.
- `clarification_node` was skipped (`clarification_attempts=0`).
- `planning_node` generated search title variants and `fetching_node` queried the live Adzuna India (`in`) API via Gemini tool calling, collecting **25** unique postings.
- `analysis_node` and `reporting_node` produced the final validated brief (`Hiring Outlook: Competitive`, `errors: []`).

## Generated Outputs

- [request.txt](request.txt) — Original hiring request prompt.
- [report.json](report.json) — Final validated JSON market brief (`MarketBriefModel`).
- [report.md](report.md) — Human-readable Markdown market brief.
- [execution_notes.json](execution_notes.json) — Execution metadata, assumptions, run notes, and error log.
