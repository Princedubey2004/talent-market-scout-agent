# Sample 1 — Clear Request

## Input

> Find recent Data Analyst job opportunities in Bangalore, India. Focus on entry-level and junior roles.

## Workflow Behavior

- Gemini API quota was exhausted during intake, so the workflow automatically switched to its deterministic fallback path without fabricating data.
- `intake_node` deterministically extracted `role="Data Analyst"`, `location="Bangalore, India"`, `seniority="Entry-level / Junior"`, and marked `is_request_clear=True`.
- `clarification_node` was skipped (`clarification_attempts=0`).
- `fetching_node` queried the live Adzuna India (`in`) API and fetched **20** unique postings (`3` recent within 14 days, `40.0%` salary disclosure across 8 valid postings).
- `analysis_node` extracted skills via deterministic keyword/alias matching (`SQL`, `Python`, `Power BI`, `AI`, `Machine Learning`) with `confidence="low"` and computed demand (`confidence="high"`) and salary statistics.
- `reporting_node` produced the final validated deterministic brief (`Hiring Outlook: Competitive`).

## Generated Outputs

- [request.txt](request.txt) — Original hiring request prompt.
- [report.json](report.json) — Final validated JSON market brief (`MarketBriefModel`).
- [report.md](report.md) — Human-readable Markdown market brief.
- [execution_notes.json](execution_notes.json) — Execution metadata, assumptions, run notes, and fallback note.
