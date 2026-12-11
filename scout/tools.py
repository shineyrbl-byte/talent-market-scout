"""The jobs API exposed as a LangChain tool.

The model sees `search_jobs(what, country, where, pages, max_days_old, title_only)`
and decides which titles to search, how many pages to pull and whether to try again.

Postings can number in the hundreds, so we do not send them back to the model.
Instead the tool returns a Command that
  * appends the full postings to state["raw_postings"] (the analysis uses these), and
  * gives the model a short ToolMessage summary (count, sample titles), which is all
    it needs to decide its next call.
tool_call_id and state are injected by LangGraph and hidden from the model's schema.
"""

from __future__ import annotations

from collections import Counter
from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from . import jobs_api
from .config import get_settings
from .schemas import CountryCode


@tool
def search_jobs(
    what: str,
    country: CountryCode,
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[dict, InjectedState],
    where: str = "",
    pages: int = 1,
    max_days_old: int = 30,
    title_only: bool = True,
) -> Command:
    """Search live job postings on Adzuna.

    Args:
        what: One job title or keyword phrase, e.g. "data analyst". Call once per title variant.
        country: Adzuna country code, e.g. "in" for India, "us" for the United States.
        where: City or region within the country. Empty string searches the whole country.
        pages: Pages of 50 results to fetch (1-4). Use more pages for common roles.
        max_days_old: Only return postings from the last N days.
        title_only: If true, match the words in the job title only (more precise).
    """
    s = get_settings()
    pages = max(1, min(int(pages), s.max_pages_per_call))
    attempt = int(state.get("attempt", 0))
    log = {"attempt": attempt, "what": what, "where": where, "country": country,
           "pages": pages, "returned": 0, "error": None}
    try:
        postings = jobs_api.search(what=what, country=country, where=where, pages=pages,
                                   max_days_old=max_days_old, title_only=title_only)
    except jobs_api.AdzunaError as e:
        log["error"] = str(e)
        update = {
            "fetch_log": [log],
            "errors": [f"search_jobs('{what}', '{where or country}'): {e}"],
            "messages": [ToolMessage(f"ERROR: {e}", tool_call_id=tool_call_id, status="error")],
        }
        if e.fatal:
            update["fatal_error"] = str(e)
        return Command(update=update)

    log["returned"] = len(postings)
    titles = Counter(p["title"] for p in postings).most_common(5)
    full = len(postings) == pages * jobs_api.RESULTS_PER_PAGE
    summary = (
        f"Found {len(postings)} postings for '{what}' in {where or country.upper()} "
        f"(last {max_days_old} days, title_only={title_only})."
        + (" More pages are probably available." if full else "")
        + (f" Common titles: {', '.join(t for t, _ in titles)}." if titles else "")
    )
    return Command(update={
        "raw_postings": postings,
        "fetch_log": [log],
        "messages": [ToolMessage(summary, tool_call_id=tool_call_id)],
    })


TOOLS = [search_jobs]
