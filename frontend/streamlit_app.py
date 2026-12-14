"""Streamlit frontend for Talent Market Scout Agent."""

import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

# Ensure project root is on sys.path when launched via `streamlit run frontend/streamlit_app.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st
from langgraph.types import Command

from app.graph import build_thread_config, talent_market_scout_graph

AUTO_OPTION = "Auto (from request)"
SENIORITY_OPTIONS = [AUTO_OPTION, "Junior", "Mid", "Senior", "Lead", "Staff", "Principal"]
WORK_MODE_OPTIONS = [AUTO_OPTION, "onsite", "hybrid", "remote"]
CURRENCY_OPTIONS = [AUTO_OPTION, "INR", "USD", "GBP", "EUR", "AUD", "CAD", "SGD"]


def build_initial_state(
    raw_request: str,
    seniority: Optional[str] = None,
    work_mode: Optional[str] = None,
    currency: Optional[str] = None,
    target_postings: int = 20,
) -> dict[str, Any]:
    """Validate user input and build initial `TalentMarketScoutState` dictionary."""
    cleaned_request = (raw_request or "").strip()
    if not cleaned_request:
        raise ValueError("Please enter a hiring request before running market research.")

    state: dict[str, Any] = {
        "raw_request": cleaned_request,
        "target_postings": max(5, min(int(target_postings), 50)),
    }
    if seniority and seniority != AUTO_OPTION:
        state["seniority"] = seniority
    if work_mode and work_mode != AUTO_OPTION:
        state["work_mode"] = work_mode
    if currency and currency != AUTO_OPTION:
        state["currency"] = currency
    return state


def extract_interrupt_questions(result: dict[str, Any]) -> list[str]:
    """Extract clarification questions from a LangGraph `__interrupt__` result."""
    interrupts = result.get("__interrupt__") or []
    if not interrupts:
        return []
    first = interrupts[0]
    payload = getattr(first, "value", first)
    if isinstance(payload, dict):
        raw_questions = payload.get("questions") or []
        return [str(q).strip() for q in raw_questions if str(q).strip()]
    if payload:
        return [str(payload).strip()]
    return []


def sanitize_error_message(exc: Exception) -> str:
    """Return a user-friendly error message without exposing credentials."""
    return (
        f"Unable to complete market research ({type(exc).__name__}). "
        "Please check your configuration and try again."
    )


def format_report_filename(role: str, ext: str) -> str:
    """Build a safe download filename for the generated report."""
    slug = re.sub(r"[^a-z0-9]+", "_", (role or "market_brief").lower()).strip("_")
    slug = slug or "market_brief"
    return f"talent_market_scout_{slug}.{ext.lstrip('.')}"


def _init_session_state() -> None:
    """Initialize Streamlit session state keys once per browser session."""
    if "thread_config" not in st.session_state:
        st.session_state["thread_config"] = None
    if "graph_result" not in st.session_state:
        st.session_state["graph_result"] = None
    if "pending_questions" not in st.session_state:
        st.session_state["pending_questions"] = []
    if "error_message" not in st.session_state:
        st.session_state["error_message"] = None


def _clear_clarification_widget_keys() -> None:
    """Remove stale clarification widget keys before starting a new run."""
    for key in list(st.session_state.keys()):
        if str(key).startswith("clarify_q_"):
            del st.session_state[key]


def _reset_session() -> None:
    """Clear current research session state."""
    st.session_state["thread_config"] = None
    st.session_state["graph_result"] = None
    st.session_state["pending_questions"] = []
    st.session_state["error_message"] = None
    _clear_clarification_widget_keys()


def _render_sidebar() -> tuple[str, str, str, int]:
    """Render sidebar optional settings and return selected values."""
    with st.sidebar:
        st.header("Optional Settings")
        seniority = st.selectbox("Seniority", SENIORITY_OPTIONS, index=0)
        work_mode = st.selectbox("Work Mode", WORK_MODE_OPTIONS, index=0)
        currency = st.selectbox("Currency", CURRENCY_OPTIONS, index=0)
        target_postings = st.slider(
            "Target Postings",
            min_value=5,
            max_value=50,
            value=20,
            step=5,
        )
        st.divider()
        if st.button("Reset Session", use_container_width=True):
            _reset_session()
            st.rerun()
    return seniority, work_mode, currency, target_postings


def _render_clarification_form(questions: list[str]) -> None:
    """Render human-in-the-loop clarification form and resume same thread."""
    st.info("Additional details are needed to run an accurate market search.")
    with st.form("clarification_form"):
        st.subheader("Clarification Questions")
        answers: list[str] = []
        for idx, question in enumerate(questions):
            ans = st.text_input(question, key=f"clarify_q_{idx}")
            answers.append(ans.strip())

        submitted = st.form_submit_button("Submit Answers", type="primary")
        if submitted:
            thread_config = st.session_state.get("thread_config")
            if not thread_config:
                st.session_state["error_message"] = (
                    "Session thread was lost. Please start a new research run."
                )
                st.rerun()
                return

            try:
                with st.spinner("Resuming market research..."):
                    result = talent_market_scout_graph.invoke(
                        Command(resume=answers),
                        config=thread_config,
                    )
                if "__interrupt__" in result:
                    st.session_state["pending_questions"] = extract_interrupt_questions(
                        result
                    )
                    st.session_state["graph_result"] = None
                else:
                    st.session_state["pending_questions"] = []
                    st.session_state["graph_result"] = result
                st.session_state["error_message"] = None
            except Exception as exc:
                st.session_state["error_message"] = sanitize_error_message(exc)
            st.rerun()


def _render_final_report(result: dict[str, Any]) -> None:
    """Render the structured market brief, metrics, and download buttons."""
    brief = result.get("market_brief") or {}
    report_json = result.get("report_json") or brief
    report_markdown = result.get("report_markdown") or ""

    role = brief.get("role") or result.get("role") or "Target Role"
    location = brief.get("location") or result.get("location") or "Target Market"

    st.divider()
    st.subheader(f"Market Brief: {role} ({location})")

    # Executive Summary
    st.markdown("### Executive Summary")
    st.write(brief.get("summary") or "No summary generated.")

    # Hiring Outlook & Market Demand metrics
    outlook = brief.get("hiring_outlook") or result.get("hiring_outlook") or "N/A"
    outlook_reason = brief.get("hiring_outlook_reason") or ""
    total_postings = brief.get("total_postings", 0)
    recent_postings = brief.get("recent_postings", 0)
    salary_data = brief.get("salary_analysis") or {}
    disclosure_pct = salary_data.get("salary_disclosure_percentage", 0.0)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Hiring Outlook", outlook)
    col2.metric("Total Postings", total_postings)
    col3.metric("Recent Postings", recent_postings)
    col4.metric("Salary Disclosure", f"{disclosure_pct}%")

    st.markdown("### Hiring Outlook")
    st.write(f"**{outlook}** — {outlook_reason}")

    st.markdown("### Market Demand")
    demand_analysis = result.get("demand_analysis") or {}
    st.write(demand_analysis.get("summary") or f"Analyzed {total_postings} unique postings.")

    # Salary Analysis (separate currency / pay-period groups)
    st.markdown("### Salary Analysis")
    salary_groups = salary_data.get("salary_groups") or []
    if salary_groups:
        st.dataframe(salary_groups, use_container_width=True, hide_index=True)
    else:
        st.write("No valid salary data disclosed in the collected postings.")

    # Most Demanded Skills & Top Employers
    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("### Most Demanded Skills")
        skills_items = (result.get("skills_analysis") or {}).get("top_items") or []
        if skills_items:
            st.dataframe(skills_items, use_container_width=True, hide_index=True)
        else:
            st.write("No verified skills were extracted from the collected postings.")

    with right_col:
        st.markdown("### Top Employers")
        top_employers = brief.get("top_employers") or result.get("top_employers") or []
        if top_employers:
            st.dataframe(top_employers, use_container_width=True, hide_index=True)
        else:
            st.write("No employer names were available in the collected postings.")

    # Key Insights
    st.markdown("### Key Insights")
    insights = brief.get("insights") or []
    if insights:
        for ins in insights:
            category = str(ins.get("category") or "insight").title()
            summary = ins.get("summary") or ""
            conf = ins.get("confidence") or "low"
            count = ins.get("postings_count", 0)
            reason = ins.get("confidence_reason") or ""
            st.markdown(
                f"- **[{category}]** {summary} "
                f"*(Confidence: {conf}, n={count} — {reason})*"
            )
    else:
        st.write("No additional market insights available.")

    # Recommendations
    st.markdown("### Recommendations")
    recommendations = brief.get("recommendations") or []
    if recommendations:
        for rec in recommendations:
            st.markdown(f"- {rec}")
    else:
        st.write("No recommendations generated.")

    # Assumptions and Limitations
    st.markdown("### Assumptions and Limitations")
    assumptions = brief.get("assumptions") or result.get("assumptions") or []
    if assumptions:
        for item in assumptions:
            st.markdown(f"- {item}")
    else:
        st.write("No additional assumptions recorded.")

    run_notes = brief.get("run_notes") or result.get("run_notes") or []
    non_fatal_errors = result.get("errors") or []
    if run_notes or non_fatal_errors:
        with st.expander("Execution Notes & Diagnostics"):
            for note in run_notes:
                st.write(f"- {note}")
            for err in non_fatal_errors:
                st.warning(str(err))

    # Downloads
    st.divider()
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="Download Report (JSON)",
            data=json.dumps(report_json, indent=2, ensure_ascii=False),
            file_name=format_report_filename(role, "json"),
            mime="application/json",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            label="Download Report (Markdown)",
            data=report_markdown,
            file_name=format_report_filename(role, "md"),
            mime="text/markdown",
            use_container_width=True,
        )


def render_app() -> None:
    """Render the Talent Market Scout Streamlit application."""
    st.set_page_config(
        page_title="Talent Market Scout",
        page_icon="🎯",
        layout="wide",
    )
    _init_session_state()

    st.title("Talent Market Scout")
    st.caption(
        "AI-powered talent market intelligence using LangGraph, Gemini, and Adzuna "
        "to analyze hiring demand, compensation bands, in-demand skills, and hiring outlook."
    )

    seniority, work_mode, currency, target_postings = _render_sidebar()

    raw_request = st.text_area(
        "Hiring Request",
        placeholder="e.g., Senior Python Engineer in Bengaluru, India (hybrid, INR)",
        height=100,
    )

    if st.button("Run Market Research", type="primary"):
        try:
            initial_state = build_initial_state(
                raw_request=raw_request,
                seniority=seniority,
                work_mode=work_mode,
                currency=currency,
                target_postings=target_postings,
            )
        except ValueError as val_err:
            st.warning(str(val_err))
        else:
            thread_config = build_thread_config()
            st.session_state["thread_config"] = thread_config
            st.session_state["pending_questions"] = []
            st.session_state["graph_result"] = None
            st.session_state["error_message"] = None
            _clear_clarification_widget_keys()

            try:
                with st.spinner("Running talent market research..."):
                    result = talent_market_scout_graph.invoke(
                        initial_state,
                        config=thread_config,
                    )
                if "__interrupt__" in result:
                    st.session_state["pending_questions"] = extract_interrupt_questions(
                        result
                    )
                else:
                    st.session_state["graph_result"] = result
            except Exception as exc:
                st.session_state["error_message"] = sanitize_error_message(exc)

    if st.session_state.get("error_message"):
        st.error(st.session_state["error_message"])

    if st.session_state.get("pending_questions"):
        _render_clarification_form(st.session_state["pending_questions"])
    elif st.session_state.get("graph_result"):
        _render_final_report(st.session_state["graph_result"])


if __name__ == "__main__":
    render_app()
