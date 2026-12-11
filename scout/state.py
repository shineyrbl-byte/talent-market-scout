"""The typed graph state.

Every node reads from and writes to one ScoutState. Fields marked with a reducer
(Annotated[..., operator.add] or add_messages) are *appended to* when a node returns
them; every other field is *overwritten*. The reducers matter in two places:

* raw_postings / fetch_log are appended by the search tool, possibly by several
  parallel tool calls in the same step, and across broadening attempts.
* skill_results is appended by parallel extract_skills branches (Send API) and
  read once they have all finished.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def keep_first_error(old: str | None, new: str | None) -> str | None:
    """Parallel tool calls may each report a fatal error in the same step; keep one."""
    return old or new


class HiringRequest(TypedDict, total=False):
    role: str                     # e.g. "Data Analyst"
    location: str                 # e.g. "Bangalore"
    seniority: str | None         # e.g. "senior"
    work_mode: str | None         # "remote" | "hybrid" | "on-site"
    currency: str | None          # requested reporting currency
    pay_period: str | None        # "annual" | "monthly" | "hourly"
    details: str | None           # anything else the user typed


class QA(TypedDict):
    question: str
    answer: str


class SearchPlan(TypedDict):
    title_variants: list[str]     # job titles to search for
    country: str                  # Adzuna country code, e.g. "in"
    where: str                    # city/region; "" means the whole country
    max_days_old: int             # only postings newer than this
    target_postings: int          # how many we would like to analyse
    title_only: bool              # match keywords in the title only (stricter)


class Posting(TypedDict, total=False):
    id: str
    title: str
    company: str
    location: str
    created: str                  # ISO timestamp from the API
    description: str              # Adzuna returns a ~500 character snippet
    url: str
    salary_min: float | None
    salary_max: float | None
    salary_is_predicted: bool     # Adzuna's own estimate, not disclosed by the employer
    contract_time: str | None
    category: str | None
    query: str                    # which search found it


class FetchLog(TypedDict, total=False):
    attempt: int
    what: str
    where: str
    country: str
    pages: int
    returned: int
    error: str | None


class BatchSkills(TypedDict):
    batch_id: int
    by_posting: dict[str, list[str]]  # posting id -> raw skill names from the LLM
    error: str | None


class ScoutState(TypedDict, total=False):
    # --- Intake and clarification -------------------------------------------
    request: HiringRequest                # normalised by the intake node
    original_request: HiringRequest       # exactly what the user typed
    is_clear: bool
    pending_questions: list[str]          # questions for the next pause
    clarify_round: int
    clarifications: Annotated[list[QA], operator.add]
    assumptions: Annotated[list[str], operator.add]
    # --- Planning --------------------------------------------------------------
    plan: SearchPlan
    plan_history: Annotated[list[dict[str, Any]], operator.add]  # one entry per attempt
    # --- Gathering (tool-calling loop) ----------------------------------------
    messages: Annotated[list[AnyMessage], add_messages]  # scout <-> tool conversation
    tool_rounds: int
    attempt: int                          # 0 = first search, 1..2 = broadened
    raw_postings: Annotated[list[Posting], operator.add]
    fetch_log: Annotated[list[FetchLog], operator.add]
    fatal_error: Annotated[str | None, keep_first_error]  # e.g. bad API key: broadening won't help
    location_widened: bool                # broadening dropped the requested city
    # --- Consolidation ---------------------------------------------------------
    postings: list[Posting]               # deduplicated, relevant postings
    dedupe_stats: dict[str, int]
    # --- Analysis ----------------------------------------------------------------
    skill_results: Annotated[list[BatchSkills], operator.add]
    stats: dict[str, Any]
    # --- Output --------------------------------------------------------------------
    evidence: list[dict[str, Any]]        # compact index of every posting analysed
    brief: dict[str, Any]
    brief_markdown: str
    errors: Annotated[list[str], operator.add]


class BatchInput(TypedDict):
    """Private input for one extract_skills branch (sent with the Send API)."""
    batch_id: int
    postings: list[Posting]
    request: HiringRequest


Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
