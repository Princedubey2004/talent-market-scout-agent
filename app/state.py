"""Typed LangGraph state schema for Talent Market Scout Agent.

Defines the main `TalentMarketScoutState` TypedDict and supporting TypedDict
structures used to pass data incrementally across LangGraph workflow nodes.
"""

from typing import Any, Optional, TypedDict


class HiringRequest(TypedDict, total=False):
    """Normalized hiring request extracted from the user's input.

    Fields:
        raw_request: Original unmodified user prompt or hiring request text.
        role: Target job title or role (e.g., "Senior Backend Engineer").
        location: Target geographic market (e.g., "Bengaluru, India").
        seniority: Target experience level (e.g., "Senior", "Mid", "Staff").
        work_mode: Preferred work arrangement ("onsite", "hybrid", "remote").
        currency: Preferred compensation currency code (e.g., "INR", "USD").
    """

    raw_request: str
    role: Optional[str]
    location: Optional[str]
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: Optional[str]


class SearchPlan(TypedDict, total=False):
    """Search strategy derived from the clarified hiring request.

    Fields:
        search_titles: Ordered list of job title variants to query.
        search_location: Normalized location string for the jobs API.
        date_range: Lookback window for postings (e.g., "30d", "60d").
        target_postings: Desired minimum number of postings to collect.
    """

    search_titles: list[str]
    search_location: Optional[str]
    date_range: Optional[str]
    target_postings: int


class JobPosting(TypedDict, total=False):
    """Normalized representation of a single job posting from Adzuna.

    Fields:
        job_id: Unique identifier of the posting from the source API.
        title: Job title as listed in the posting.
        company: Hiring organization name.
        location: Job location string.
        work_mode: Inferred or explicit work mode ("onsite", "hybrid", "remote").
        salary_min: Minimum advertised salary, if available.
        salary_max: Maximum advertised salary, if available.
        salary_currency: Currency code associated with the salary figures.
        created_at: ISO-8601 timestamp or date string when posted.
        description: Full or snippet job description text.
        skills: Extracted skill keywords associated with the posting.
        url: Canonical link to the job posting.
    """

    job_id: str
    title: str
    company: Optional[str]
    location: Optional[str]
    work_mode: Optional[str]
    salary_min: Optional[float]
    salary_max: Optional[float]
    salary_currency: Optional[str]
    created_at: Optional[str]
    description: Optional[str]
    skills: list[str]
    url: Optional[str]


class SalaryGroup(TypedDict, total=False):
    """Compensation statistics for a single (currency, salary_period) group.

    Fields:
        currency: Currency code (may be inferred from Adzuna country code).
        salary_period: Compensation reporting period ("yearly", "monthly",
            "hourly", or "unknown").
        sample_size: Number of postings in this currency/period group.
        min_salary: Lowest observed salary in this group.
        max_salary: Highest observed salary in this group.
        median_salary: Median compensation in this group.
        mean_salary: Arithmetic mean compensation in this group.
        p25_salary: 25th percentile salary in this group.
        p75_salary: 75th percentile salary in this group.
    """

    currency: Optional[str]
    salary_period: str
    sample_size: int
    min_salary: Optional[float]
    max_salary: Optional[float]
    median_salary: Optional[float]
    mean_salary: Optional[float]
    p25_salary: Optional[float]
    p75_salary: Optional[float]


class SalaryAnalysis(TypedDict, total=False):
    """Aggregated compensation statistics computed from collected postings.

    Fields:
        currency: Currency code used for the primary reported figures.
        salary_period: Compensation reporting period (e.g., "yearly",
            "monthly", "hourly", "unknown").
        sample_size: Number of postings in the primary salary group.
        min_salary: Lowest observed salary in the primary group.
        max_salary: Highest observed salary in the primary group.
        median_salary: Median compensation across the primary group.
        mean_salary: Arithmetic mean compensation across the primary group.
        p25_salary: 25th percentile salary in the primary group.
        p75_salary: 75th percentile salary in the primary group.
        salary_groups: Independent statistics grouped by `(currency, salary_period)`.
        notes: Caveats or observations on salary data quality.
    """

    currency: Optional[str]
    salary_period: Optional[str]
    sample_size: int
    min_salary: Optional[float]
    max_salary: Optional[float]
    median_salary: Optional[float]
    mean_salary: Optional[float]
    p25_salary: Optional[float]
    p75_salary: Optional[float]
    salary_groups: list[SalaryGroup]
    notes: list[str]


class MarketInsight(TypedDict, total=False):
    """Structured analytical summary for demand, skills, or market trends.

    Fields:
        summary: Concise narrative takeaway for this analytical dimension.
        key_findings: Bullet-level insights derived from the postings data.
        metrics: Quantitative metrics supporting the findings.
        top_items: Ranked entities (e.g., top skills or demand segments).
        postings_count: Number of job postings supporting this insight.
        confidence: Qualitative confidence level ("high", "medium", "low").
        confidence_reason: Explanation for why the confidence level was assigned.
    """

    summary: str
    key_findings: list[str]
    metrics: dict[str, Any]
    top_items: list[dict[str, Any]]
    postings_count: int
    confidence: Optional[str]
    confidence_reason: str


class MarketBrief(TypedDict, total=False):
    """Final synthesized talent market brief for the hiring stakeholder.

    Fields:
        executive_summary: High-level overview of the talent market findings.
        hiring_outlook: Overall market assessment (e.g., "Competitive", "Balanced").
        demand_summary: Summary of hiring volume and role demand.
        salary_summary: Summary of compensation benchmarks.
        skills_summary: Summary of in-demand technical and domain skills.
        top_employers: Leading companies actively hiring for the target role.
        insights: Structured market insights with confidence metadata.
        recommendations: Actionable recruiting and sourcing recommendations.
        assumptions: Explicit assumptions made during scoping and analysis.
    """

    executive_summary: str
    hiring_outlook: str
    demand_summary: str
    salary_summary: str
    skills_summary: str
    top_employers: list[dict[str, Any]]
    insights: list[MarketInsight]
    recommendations: list[str]
    assumptions: list[str]


class TalentMarketScoutState(TypedDict, total=False):
    """Main LangGraph state schema for the Talent Market Scout Agent.

    Uses `total=False` so nodes can populate fields incrementally across the
    clarification, search planning, job fetching, analysis, and reporting stages.

    Field Groups:
        - HIRING REQUEST: Core normalized role parameters (`role`, `location`,
          `seniority`, `work_mode`, `currency`) and optional `raw_request`.
        - CLARIFICATION: Request clarity flag, generated questions, user answers,
          and attempt counter.
        - SEARCH PLANNING: Title variants, normalized location, lookback window,
          and target posting count.
        - JOB FETCHING: Raw and deduplicated postings, fetch counts, retry
          tracking, and completion status.
        - ANALYSIS: Demand, salary, skills, and top-employer analytical outputs.
        - FINAL OUTPUT: Synthesized `MarketBrief`, JSON/Markdown reports, and
          overall hiring outlook.
        - RUN TRACKING: Audit trail of questions asked, assumptions, run notes,
          and non-fatal errors.
    """

    # HIRING REQUEST
    raw_request: str
    role: Optional[str]
    location: Optional[str]
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: Optional[str]

    # CLARIFICATION
    is_request_clear: bool
    clarification_questions: list[str]
    clarification_answers: dict[str, str]
    clarification_attempts: int

    # SEARCH PLANNING
    search_titles: list[str]
    search_location: Optional[str]
    date_range: Optional[str]
    target_postings: int

    # JOB FETCHING
    postings: list[JobPosting]
    unique_postings: list[JobPosting]
    total_fetched: int
    retry_count: int
    search_complete: bool

    # ANALYSIS
    demand_analysis: MarketInsight
    salary_analysis: SalaryAnalysis
    skills_analysis: MarketInsight
    top_employers: list[dict[str, Any]]

    # FINAL OUTPUT
    market_brief: MarketBrief
    report_json: dict[str, Any]
    report_markdown: str
    hiring_outlook: str

    # RUN TRACKING
    questions_asked: list[str]
    assumptions: list[str]
    run_notes: list[str]
    errors: list[str]
