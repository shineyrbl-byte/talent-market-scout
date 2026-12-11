"""Pydantic models.

Two groups:
1. LLM output schemas (ClarityCheck, PlanDraft, BatchSkillsOut, BriefDraft). These are
   passed to with_structured_output(), so the model fills typed fields and we never
   parse free text.
2. The final MarketBrief. The LLM writes only the prose parts (BriefDraft); every
   number, confidence tag and the salary band are filled in by code from the
   computed statistics, so they always trace back to real postings.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .config import ADZUNA_COUNTRIES

CountryCode = Literal[
    "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "in",
    "it", "mx", "nl", "nz", "pl", "sg", "za",
]
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
EvidenceKey = Literal[
    "demand_volume", "recency", "employers", "locations",
    "salary", "pay_disclosure", "skills", "work_pattern",
]


# --------------------------------------------------------------------------- intake
class ClarityCheck(BaseModel):
    """The intake node's judgement of whether the request can be searched as-is."""

    is_clear: bool = Field(description="True if role and location are specific enough to search a jobs board.")
    questions: list[str] = Field(
        default_factory=list, max_length=3,
        description="1-3 short, targeted questions. Empty when is_clear is true.",
    )
    role: str = Field(description="Best interpretation of the role as a searchable job title.")
    location: str = Field(description="Best interpretation of the location (city, region or country).")
    country: CountryCode | None = Field(
        description="Adzuna country code for the location, or null if the country is not supported or unknown.",
    )
    seniority: str | None = None
    work_mode: Literal["remote", "hybrid", "on-site"] | None = None
    assumptions: list[str] = Field(
        default_factory=list,
        description="Interpretations you made that the user did not state explicitly.",
    )


# --------------------------------------------------------------------------- planning
class PlanDraft(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=5,
                                      description="Job titles employers actually use for this role, most common first.")
    where: str = Field(description='City or region to search. Use "" for the whole country.')
    max_days_old: int = Field(ge=7, le=120, description="Only include postings from the last N days.")
    target_postings: int = Field(ge=20, le=500)
    title_only: bool = Field(True, description="Match the title only (precise) rather than the whole ad.")

    @field_validator("title_variants")
    @classmethod
    def _dedupe_titles(cls, v: list[str]) -> list[str]:
        seen, out = set(), []
        for t in v:
            k = t.strip().lower()
            if k and k not in seen:
                seen.add(k)
                out.append(t.strip())
        return out


class TitleVariants(BaseModel):
    """Extra synonyms proposed when broadening."""
    extra_titles: list[str] = Field(default_factory=list, max_length=4)


# --------------------------------------------------------------------------- analysis
class PostingSkillsOut(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list,
                              description="Skills, tools or qualifications explicitly mentioned in this posting.")


class BatchSkillsOut(BaseModel):
    items: list[PostingSkillsOut]


# --------------------------------------------------------------------------- brief
class InsightDraft(BaseModel):
    finding: str = Field(description="One specific sentence. Numbers must come from STATS.")
    evidence: EvidenceKey = Field(description="Which block of STATS supports this finding.")


class BriefDraft(BaseModel):
    """What the LLM writes. Code turns this into a MarketBrief."""
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft] = Field(min_length=2, max_length=7)
    recommended_title: str
    lead_skills: list[str] = Field(min_length=1, max_length=6,
                                   description="Skills to lead the job description with, taken from STATS.top_skills.")
    hiring_outlook: Outlook
    outlook_reason: str = Field(description="One line explaining the outlook.")


class Insight(BaseModel):
    finding: str
    evidence: EvidenceKey
    confidence: Confidence
    postings_behind_it: int
    confidence_reason: str


class SalaryBand(BaseModel):
    currency: str
    period: Literal["annual", "monthly", "hourly"]
    low: float | None = Field(None, description="25th percentile of disclosed pay")
    high: float | None = Field(None, description="75th percentile of disclosed pay")
    median: float | None = None
    based_on_postings: int = 0
    note: str | None = None


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class QARecord(BaseModel):
    question: str
    answer: str


class SearchAttempt(BaseModel):
    attempt: int
    title_variants: list[str]
    country: str
    where: str
    max_days_old: int
    title_only: bool
    change: str | None = None


class RunNotes(BaseModel):
    questions_asked: list[QARecord]
    postings_fetched: int
    duplicates_removed: int
    irrelevant_removed: int
    postings_analysed: int
    search_attempts: list[SearchAttempt]
    broadened: bool
    below_target: bool
    assumptions: list[str]
    errors: list[str]
    data_source: str
    generated_at: str


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


def currency_for(country: str | None) -> str | None:
    return ADZUNA_COUNTRIES.get(country or "")
