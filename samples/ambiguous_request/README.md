# Sample 2 — Ambiguous Request (Human-in-the-Loop)

## Initial Input

> Find Engineer jobs in Texas.

## Clarification Interaction

1. `intake_node` detected `"Engineer"` as overly broad/ambiguous (`role=None`, `location="Texas"`, `is_request_clear=False`) and routed to `clarification_node`.
2. `clarification_node` paused the graph via LangGraph `interrupt()` with 3 targeted questions:
   - `"What specific job role or title are you hiring for?"`
   - `"What seniority level are you targeting (e.g., Junior, Mid, Senior, Staff)?"`
   - `"What work mode is preferred (onsite, hybrid, or remote)?"`
3. The workflow resumed on the **same `thread_id`** using `Command(resume=...)` with:
   - `role`: `Software Engineer`
   - `seniority`: `Mid-level`
   - `work_mode`: `Any`
4. `fetching_node` resolved `Texas` to Adzuna US (`us`) and fetched **20** unique postings.
5. `analysis_node` and `reporting_node` produced the final validated brief (`Hiring Outlook: Competitive`, `errors: []`).

## Generated Outputs

- [request.txt](request.txt) — Original ambiguous hiring request prompt.
- [clarification.json](clarification.json) — Recorded `interrupt()` questions and `Command(resume=...)` answers.
- [report.json](report.json) — Final validated JSON market brief (`MarketBriefModel`).
- [report.md](report.md) — Human-readable Markdown market brief.
- [execution_notes.json](execution_notes.json) — Execution metadata, assumptions, run notes, and error log.
