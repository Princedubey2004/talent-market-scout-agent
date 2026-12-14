"""Final report generation node assembling validated JSON and Markdown briefs."""

import json
import logging
from typing import Any

from pydantic import ValidationError

from app.llm import (
    get_llm,
    has_quota_exhausted,
    invoke_with_retry,
    is_quota_exhausted_error,
)
from app.schemas.report import (
    ConfidenceLevel,
    HiringOutlook,
    MarketBriefModel,
    MarketInsightModel,
    SalaryAnalysisModel,
    SalaryGroupModel,
)
from app.state import TalentMarketScoutState

logger = logging.getLogger(__name__)

REPORTING_SYSTEM_PROMPT = (
    "You are a senior talent market analyst preparing an executive hiring brief. "
    "Using ONLY the verified statistics, salary groups, skills, employers, and "
    "insights provided, write a concise executive summary, assign hiring_outlook "
    "('Favourable', 'Competitive', or 'Hard to fill') with a one-line "
    "evidence-based hiring_outlook_reason, and provide practical recommendations "
    "covering job title targeting, salary positioning, and skills to prioritize. "
    "Never invent numbers, salaries, companies, or skills."
)


def _to_confidence_level(raw_value: Any) -> ConfidenceLevel:
    """Safely normalize a confidence string into `ConfidenceLevel`."""
    text = str(raw_value or "low").strip().lower()
    if text == "high":
        return ConfidenceLevel.HIGH
    if text == "medium":
        return ConfidenceLevel.MEDIUM
    return ConfidenceLevel.LOW


def _build_salary_model(
    salary_data: dict[str, Any],
    total_postings: int,
) -> SalaryAnalysisModel:
    """Construct a validated `SalaryAnalysisModel` from analysis state."""
    sample_size = max(0, int(salary_data.get("sample_size") or 0))
    raw_groups = list(salary_data.get("salary_groups") or [])

    total_disclosed = sum(
        max(0, int(grp.get("sample_size") or 0))
        for grp in raw_groups
        if isinstance(grp, dict)
    )
    if total_disclosed == 0:
        total_disclosed = sample_size

    disclosure_pct = (
        min(100.0, round((total_disclosed / total_postings) * 100.0, 2))
        if total_postings > 0
        else 0.0
    )

    salary_groups: list[SalaryGroupModel] = []
    for grp in raw_groups:
        if not isinstance(grp, dict):
            continue
        salary_groups.append(
            SalaryGroupModel(
                currency=grp.get("currency"),
                salary_period=grp.get("salary_period") or "unknown",
                sample_size=max(0, int(grp.get("sample_size") or 0)),
                min_salary=grp.get("min_salary"),
                max_salary=grp.get("max_salary"),
                median_salary=grp.get("median_salary"),
                mean_salary=grp.get("mean_salary"),
                p25_salary=grp.get("p25_salary"),
                p75_salary=grp.get("p75_salary"),
            )
        )

    return SalaryAnalysisModel(
        currency=salary_data.get("currency"),
        salary_period=salary_data.get("salary_period") or "unknown",
        sample_size=sample_size,
        min_salary=salary_data.get("min_salary"),
        max_salary=salary_data.get("max_salary"),
        median_salary=salary_data.get("median_salary"),
        mean_salary=salary_data.get("mean_salary"),
        p25_salary=salary_data.get("p25_salary"),
        p75_salary=salary_data.get("p75_salary"),
        salary_disclosure_percentage=disclosure_pct,
        salary_groups=salary_groups,
        notes=list(salary_data.get("notes") or []),
    )


def _build_insight_model(
    category: str,
    raw_insight: dict[str, Any],
    fallback_summary: str,
) -> MarketInsightModel:
    """Convert an analysis `MarketInsight` dict into a validated `MarketInsightModel`."""
    summary = str(raw_insight.get("summary") or "").strip() or fallback_summary
    postings_count = max(0, int(raw_insight.get("postings_count") or 0))
    confidence = _to_confidence_level(raw_insight.get("confidence"))
    confidence_reason = (
        str(raw_insight.get("confidence_reason") or "").strip()
        or f"Based on {postings_count} supporting posting(s)."
    )
    key_findings = [
        str(item) for item in (raw_insight.get("key_findings") or []) if str(item).strip()
    ]
    return MarketInsightModel(
        category=category,
        summary=summary,
        key_findings=key_findings,
        postings_count=postings_count,
        confidence=confidence,
        confidence_reason=confidence_reason,
    )


def _determine_hiring_outlook(
    total_postings: int,
    top_employers_count: int,
) -> tuple[HiringOutlook, str]:
    """Deterministically assess hiring outlook from observed posting and employer counts."""
    if total_postings == 0:
        return (
            HiringOutlook.HARD_TO_FILL,
            "No active job postings were retrieved, indicating scarce or unverified market supply.",
        )
    if total_postings < 8:
        return (
            HiringOutlook.HARD_TO_FILL,
            f"Low posting volume ({total_postings} unique postings) indicates a niche or constrained talent market.",
        )
    if total_postings >= 20 and top_employers_count >= 5:
        return (
            HiringOutlook.COMPETITIVE,
            f"High demand across {total_postings} postings and {top_employers_count} active employers creates strong competition.",
        )
    return (
        HiringOutlook.FAVOURABLE,
        f"Moderate posting volume ({total_postings} unique postings) suggests balanced sourcing conditions.",
    )


def _build_deterministic_recommendations(
    role: str,
    search_titles: list[str],
    salary_model: SalaryAnalysisModel,
    skills_data: dict[str, Any],
    total_postings: int,
) -> list[str]:
    """Generate practical, evidence-backed recommendations without fabricating data."""
    recommendations: list[str] = []

    if search_titles:
        titles_str = ", ".join(search_titles[:3])
        recommendations.append(
            f"Job title targeting: Focus sourcing queries on {titles_str} based on the planned role variants."
        )
    else:
        recommendations.append(
            f"Job title targeting: Use '{role}' and closely related functional equivalents when sourcing."
        )

    if salary_model.sample_size > 0 and salary_model.median_salary is not None:
        curr = salary_model.currency or "local currency"
        recommendations.append(
            f"Salary positioning: Benchmark offers around the observed median of "
            f"{salary_model.median_salary:,.2f} {curr} ({salary_model.salary_period}) "
            f"across {salary_model.sample_size} disclosed posting(s)."
        )
    else:
        recommendations.append(
            "Salary positioning: No valid salary benchmarks were disclosed in postings; "
            "rely on internal compensation bands and recruiter market calibration."
        )

    top_skills = list(skills_data.get("top_items") or [])
    if top_skills:
        skill_names = ", ".join(
            f"{item['skill']} ({item['count']}/{total_postings})"
            for item in top_skills[:3]
            if isinstance(item, dict) and item.get("skill")
        )
        if skill_names:
            recommendations.append(
                f"Skills to prioritize: Screen candidates for {skill_names} as evidenced in collected postings."
            )
    else:
        recommendations.append(
            "Skills to prioritize: Insufficient verified skill mentions in postings; "
            "align screening criteria directly with the hiring manager's core requirements."
        )

    return recommendations


def _build_fallback_brief(
    role: str,
    location: str,
    total_postings: int,
    recent_postings: int,
    top_employers: list[dict[str, Any]],
    salary_model: SalaryAnalysisModel,
    skills_model: MarketInsightModel | None,
    insights: list[MarketInsightModel],
    recommendations: list[str],
    hiring_outlook: HiringOutlook,
    hiring_outlook_reason: str,
    assumptions: list[str],
    run_notes: list[str],
) -> MarketBriefModel:
    """Assemble a validated deterministic `MarketBriefModel` from existing analysis."""
    if total_postings == 0:
        summary = (
            f"No job postings were retrieved for {role} in {location}. "
            "Market conclusions are limited until valid postings are collected."
        )
    else:
        summary = (
            f"Analyzed {total_postings} unique job posting(s) for {role} in {location} "
            f"({recent_postings} recent). Salary disclosure rate is "
            f"{salary_model.salary_disclosure_percentage}%."
        )

    return MarketBriefModel(
        role=role,
        location=location,
        summary=summary,
        total_postings=total_postings,
        recent_postings=recent_postings,
        top_employers=top_employers,
        salary_analysis=salary_model,
        skills_analysis=skills_model,
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=hiring_outlook,
        hiring_outlook_reason=hiring_outlook_reason,
        assumptions=assumptions,
        run_notes=run_notes,
    )


def _render_markdown_report(
    brief: MarketBriefModel,
    demand_data: dict[str, Any],
    skills_data: dict[str, Any],
) -> str:
    """Render a readable Markdown market brief with all required sections."""
    lines: list[str] = [
        f"# Talent Market Scout Brief: {brief.role} ({brief.location})",
        "",
        "## Executive Summary",
        brief.summary,
        "",
        "## Market Demand",
        f"- **Total Unique Postings:** {brief.total_postings}",
        f"- **Recent Postings:** {brief.recent_postings}",
    ]
    demand_summary = demand_data.get("summary")
    if demand_summary:
        lines.append(f"- **Demand Summary:** {demand_summary}")

    lines.extend(["", "## Salary Analysis"])
    sal = brief.salary_analysis
    lines.append(
        f"- **Salary Disclosure Rate:** {sal.salary_disclosure_percentage}%"
    )
    if sal.salary_groups:
        for grp in sal.salary_groups:
            curr = grp.currency or "Unspecified Currency"
            lines.append(
                f"- **{curr} ({grp.salary_period}, n={grp.sample_size}):** "
                f"Min {grp.min_salary:,.2f} | P25 {grp.p25_salary:,.2f} | "
                f"Median {grp.median_salary:,.2f} | Mean {grp.mean_salary:,.2f} | "
                f"P75 {grp.p75_salary:,.2f} | Max {grp.max_salary:,.2f}"
            )
    else:
        lines.append("- No valid salary data disclosed in the collected postings.")

    lines.extend(["", "## Most Demanded Skills"])
    top_skills = list(skills_data.get("top_items") or [])
    if top_skills:
        for item in top_skills:
            lines.append(
                f"- **{item['skill']}**: {item['count']} postings ({item['percentage']}%)"
            )
    else:
        lines.append("- No verified skills were extracted from the collected postings.")

    lines.extend(["", "## Top Employers"])
    if brief.top_employers:
        for emp in brief.top_employers:
            if isinstance(emp, dict):
                lines.append(
                    f"- **{emp.get('company', 'Unknown')}**: "
                    f"{emp.get('postings_count', 0)} postings ({emp.get('percentage', 0)}%)"
                )
            else:
                lines.append(f"- {emp}")
    else:
        lines.append("- No employer names were available in the collected postings.")

    lines.extend(["", "## Key Insights"])
    if brief.insights:
        for ins in brief.insights:
            lines.append(
                f"- **[{ins.category.title()}]** {ins.summary} "
                f"*(Confidence: {ins.confidence.value}, n={ins.postings_count}; {ins.confidence_reason})*"
            )
    else:
        lines.append("- No additional market insights available.")

    lines.extend(
        [
            "",
            "## Hiring Outlook",
            f"- **Outlook:** {brief.hiring_outlook.value}",
            f"- **Rationale:** {brief.hiring_outlook_reason}",
            "",
            "## Recommendations",
        ]
    )
    for rec in brief.recommendations:
        lines.append(f"- {rec}")

    lines.extend(["", "## Assumptions and Limitations"])
    if brief.assumptions:
        for item in brief.assumptions:
            lines.append(f"- {item}")
    else:
        lines.append("- No additional assumptions recorded.")
    if brief.run_notes:
        lines.append("")
        lines.append("### Run Notes")
        for note in brief.run_notes:
            lines.append(f"- {note}")

    return "\n".join(lines)


def reporting_node(state: TalentMarketScoutState) -> dict[str, Any]:
    """Generate validated JSON and Markdown market brief from analysis state.

    Uses Gemini structured output (`MarketBriefModel`) grounded strictly in
    observed analysis data, falling back deterministically if Gemini fails or
    returns invalid output.

    Args:
        state: Current `TalentMarketScoutState` dictionary.

    Returns:
        Partial state update with `market_brief`, `report_json`,
        `report_markdown`, `hiring_outlook`, `run_notes`, and `errors`.
    """
    role = (state.get("role") or "Target Role").strip() or "Target Role"
    location = (
        (state.get("location") or state.get("search_location") or "Not specified").strip()
        or "Not specified"
    )

    demand_data = dict(state.get("demand_analysis") or {})
    salary_data = dict(state.get("salary_analysis") or {})
    skills_data = dict(state.get("skills_analysis") or {})
    top_employers = list(state.get("top_employers") or [])
    search_titles = list(state.get("search_titles") or [])
    assumptions = list(state.get("assumptions") or [])
    run_notes = list(state.get("run_notes") or [])
    errors = list(state.get("errors") or [])

    raw_postings = list(state.get("unique_postings") or state.get("postings") or [])
    demand_metrics = demand_data.get("metrics") or {}
    total_postings = max(
        0,
        int(demand_metrics.get("total_postings") if "total_postings" in demand_metrics else len(raw_postings)),
    )
    recent_postings = max(0, int(demand_metrics.get("recent_postings") or 0))

    salary_model = _build_salary_model(salary_data, total_postings)
    demand_insight = _build_insight_model(
        "demand",
        demand_data,
        f"Analyzed {total_postings} unique posting(s) for {role} in {location}.",
    )
    skills_insight = (
        _build_insight_model(
            "skills",
            skills_data,
            f"Skills analysis across {total_postings} posting(s).",
        )
        if skills_data
        else None
    )

    grounded_insights = [demand_insight]
    if skills_insight is not None:
        grounded_insights.append(skills_insight)

    det_outlook, det_reason = _determine_hiring_outlook(total_postings, len(top_employers))
    det_recommendations = _build_deterministic_recommendations(
        role=role,
        search_titles=search_titles,
        salary_model=salary_model,
        skills_data=skills_data,
        total_postings=total_postings,
    )

    fallback_brief = _build_fallback_brief(
        role=role,
        location=location,
        total_postings=total_postings,
        recent_postings=recent_postings,
        top_employers=top_employers,
        salary_model=salary_model,
        skills_model=skills_insight,
        insights=grounded_insights,
        recommendations=det_recommendations,
        hiring_outlook=det_outlook,
        hiring_outlook_reason=det_reason,
        assumptions=assumptions,
        run_notes=run_notes,
    )

    final_brief = fallback_brief
    used_fallback = False

    if total_postings == 0 or has_quota_exhausted(errors):
        used_fallback = True
        reason_note = (
            "Reporting node used deterministic brief (0 postings fetched)."
            if total_postings == 0
            else "Reporting node used deterministic fallback (Gemini quota exhausted)."
        )
        run_notes.append(reason_note)
        final_brief = fallback_brief.model_copy(update={"run_notes": run_notes})
    else:
        try:
            llm = get_llm()
            structured_llm = llm.with_structured_output(MarketBriefModel)
            context_payload = {
                "role": role,
                "location": location,
                "total_postings": total_postings,
                "recent_postings": recent_postings,
                "search_titles": search_titles,
                "top_employers": top_employers,
                "salary_analysis": salary_model.model_dump(mode="json"),
                "skills_analysis": skills_insight.model_dump(mode="json") if skills_insight else None,
                "top_skills": list(skills_data.get("top_items") or [])[:10],
                "demand_insight": demand_insight.model_dump(mode="json"),
                "assumptions": assumptions,
            }
            llm_result = invoke_with_retry(
                structured_llm,
                [
                    ("system", REPORTING_SYSTEM_PROMPT),
                    ("human", json.dumps(context_payload, ensure_ascii=False)),
                ],
            )
            validated_llm = MarketBriefModel.model_validate(
                llm_result.model_dump() if isinstance(llm_result, MarketBriefModel) else llm_result
            )
            run_notes.append("Reporting node generated final brief using Gemini.")
            final_brief = MarketBriefModel(
                role=role,
                location=location,
                summary=validated_llm.summary,
                total_postings=total_postings,
                recent_postings=recent_postings,
                top_employers=top_employers,
                salary_analysis=salary_model,
                skills_analysis=skills_insight,
                insights=grounded_insights,
                recommendations=validated_llm.recommendations or det_recommendations,
                hiring_outlook=validated_llm.hiring_outlook,
                hiring_outlook_reason=validated_llm.hiring_outlook_reason,
                assumptions=assumptions,
                run_notes=run_notes,
            )
        except (ValidationError, Exception) as exc:
            used_fallback = True
            if is_quota_exhausted_error(exc):
                safe_err = f"Reporting LLM fallback triggered (quota exhausted: {type(exc).__name__})."
            else:
                safe_err = f"Reporting LLM fallback triggered ({type(exc).__name__})."
            logger.warning(safe_err)
            errors.append(safe_err)
            run_notes.append(
                "Reporting node used deterministic fallback brief from existing analysis data."
            )
            final_brief = fallback_brief.model_copy(update={"run_notes": run_notes})

    if not used_fallback:
        final_brief = final_brief.model_copy(update={"run_notes": run_notes})

    brief_json = final_brief.model_dump(mode="json")
    report_markdown = _render_markdown_report(final_brief, demand_data, skills_data)

    return {
        "market_brief": brief_json,
        "report_json": brief_json,
        "report_markdown": report_markdown,
        "hiring_outlook": final_brief.hiring_outlook.value,
        "run_notes": run_notes,
        "errors": errors,
    }
