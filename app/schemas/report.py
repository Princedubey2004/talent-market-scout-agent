"""Pydantic models for structured market analysis and final report generation."""

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class ConfidenceLevel(str, Enum):
    """Confidence level assigned to an analytical market insight."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class HiringOutlook(str, Enum):
    """Overall hiring market difficulty assessment for a target role."""

    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


SalaryPeriod = Literal["yearly", "monthly", "hourly", "unknown"]


class SalaryGroupModel(BaseModel):
    """Compensation statistics for a single (currency, salary_period) group."""

    currency: Optional[str] = Field(
        default=None,
        description="ISO currency code (may be inferred from Adzuna country code).",
    )
    salary_period: SalaryPeriod = Field(
        default="unknown",
        description="Compensation reporting period: yearly, monthly, hourly, or unknown.",
    )
    sample_size: int = Field(
        default=0,
        ge=0,
        description="Number of postings in this currency and period group.",
    )
    min_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Minimum observed salary in this group.",
    )
    max_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Maximum observed salary in this group.",
    )
    median_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Median observed salary in this group.",
    )
    mean_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Arithmetic mean observed salary in this group.",
    )
    p25_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="25th percentile salary in this group.",
    )
    p75_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="75th percentile salary in this group.",
    )

    @model_validator(mode="after")
    def validate_salary_bounds(self) -> "SalaryGroupModel":
        """Ensure min_salary does not exceed max_salary when both are provided."""
        if (
            self.min_salary is not None
            and self.max_salary is not None
            and self.min_salary > self.max_salary
        ):
            raise ValueError("min_salary cannot be greater than max_salary.")
        return self


class SalaryAnalysisModel(BaseModel):
    """Structured compensation statistics derived from job postings."""

    currency: Optional[str] = Field(
        default=None,
        description="ISO currency code for reported salary figures (e.g., INR, USD).",
    )
    salary_period: SalaryPeriod = Field(
        default="unknown",
        description="Compensation reporting period: yearly, monthly, hourly, or unknown.",
    )
    sample_size: int = Field(
        default=0,
        ge=0,
        description="Number of job postings containing usable salary information.",
    )
    min_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Minimum observed salary across postings with salary data.",
    )
    max_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Maximum observed salary across postings with salary data.",
    )
    median_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Median observed salary across postings with salary data.",
    )
    mean_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Arithmetic mean observed salary across postings with salary data.",
    )
    p25_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="25th percentile salary across postings with salary data.",
    )
    p75_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="75th percentile salary across postings with salary data.",
    )
    salary_disclosure_percentage: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Percentage (0-100) of analyzed postings that disclose salary.",
    )
    salary_groups: list[SalaryGroupModel] = Field(
        default_factory=list,
        description="Independent salary statistics grouped by currency and salary period.",
    )
    notes: list[str] = Field(
        default_factory=list,
        description="Caveats, normalization notes, or observations on salary data.",
    )

    @model_validator(mode="after")
    def validate_salary_bounds(self) -> "SalaryAnalysisModel":
        """Ensure min_salary does not exceed max_salary when both are provided."""
        if (
            self.min_salary is not None
            and self.max_salary is not None
            and self.min_salary > self.max_salary
        ):
            raise ValueError("min_salary cannot be greater than max_salary.")
        return self


class MarketInsightModel(BaseModel):
    """Structured analytical insight with supporting evidence and confidence."""

    category: str = Field(
        ...,
        min_length=1,
        description="Analytical dimension (e.g., demand, skills, compensation, employers).",
    )
    summary: str = Field(
        ...,
        min_length=1,
        description="Concise narrative takeaway for this market insight.",
    )
    key_findings: list[str] = Field(
        default_factory=list,
        description="Supporting bullet-point findings observed in the postings.",
    )
    postings_count: int = Field(
        default=0,
        ge=0,
        description="Number of job postings supporting this insight.",
    )
    confidence: ConfidenceLevel = Field(
        ...,
        description="Confidence level for this insight (high, medium, or low).",
    )
    confidence_reason: str = Field(
        ...,
        min_length=1,
        description="Explanation of why the assigned confidence level is warranted.",
    )


class MarketBriefModel(BaseModel):
    """Final structured talent market brief for hiring stakeholders."""

    role: str = Field(
        ...,
        min_length=1,
        description="Target role or job title analyzed.",
    )
    location: str = Field(
        ...,
        min_length=1,
        description="Target geographic market or location analyzed.",
    )
    summary: str = Field(
        ...,
        min_length=1,
        description="Executive summary of the talent market findings.",
    )
    total_postings: int = Field(
        default=0,
        ge=0,
        description="Total number of unique job postings analyzed.",
    )
    recent_postings: int = Field(
        default=0,
        ge=0,
        description="Number of postings published within the recent lookback window.",
    )
    top_employers: list[dict[str, Any] | str] = Field(
        default_factory=list,
        description="Leading companies actively hiring for the target role.",
    )
    salary_analysis: SalaryAnalysisModel = Field(
        default_factory=SalaryAnalysisModel,
        description="Compensation benchmark statistics and disclosure metrics.",
    )
    skills_analysis: Optional[MarketInsightModel] = Field(
        default=None,
        description="Structured insight summarizing in-demand skills.",
    )
    insights: list[MarketInsightModel] = Field(
        default_factory=list,
        description="Structured market insights with confidence metadata.",
    )
    recommendations: list[str] = Field(
        default_factory=list,
        description="Actionable recruiting, sourcing, and compensation recommendations.",
    )
    hiring_outlook: HiringOutlook = Field(
        ...,
        description="Overall hiring outlook: Favourable, Competitive, or Hard to fill.",
    )
    hiring_outlook_reason: str = Field(
        ...,
        min_length=1,
        description="Rationale supporting the assigned hiring outlook.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Explicit assumptions made during scoping and analysis.",
    )
    run_notes: list[str] = Field(
        default_factory=list,
        description="Operational notes or caveats recorded during execution.",
    )
