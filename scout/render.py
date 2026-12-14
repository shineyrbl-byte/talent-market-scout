"""Render a MarketBrief as readable Markdown (deterministic: no LLM involved)."""

from __future__ import annotations

from .salary import fmt_money
from .schemas import MarketBrief

_BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "🔴 Low"}


def render_markdown(b: MarketBrief) -> str:
    r, n, band = b.recommendations, b.run_notes, b.recommendations.salary_band
    lines = [f"# Talent Market Brief: {b.role}, {b.location}", ""]
    if n.below_target:
        lines += [f"> **Thin data:** only {n.postings_analysed} relevant postings were found"
                  + (" even after broadening the search" if n.broadened else "")
                  + ". Treat the findings below as directional.", ""]
    lines += ["## Summary", "", b.summary, "",
              f"## Hiring outlook: **{b.hiring_outlook.rating}**", "", b.hiring_outlook.reason, "",
              "## Insights", ""]
    for i in b.insights:
        lines.append(f"- {i.finding}  \n  *{_BADGE[i.confidence]} confidence · {i.postings_behind_it} postings · "
                     f"{i.confidence_reason}*")
    lines += ["", "## Recommendations", "", f"- **Job title:** {r.job_title}"]
    if band.low is not None and band.high is not None:
        lines.append(f"- **Salary band ({band.period}, {band.currency}):** {fmt_money(band.low, band.currency)} "
                     f"to {fmt_money(band.high, band.currency)} (middle 50%), median "
                     f"{fmt_money(band.median, band.currency)}, from {band.based_on_postings} postings with disclosed pay")
    else:
        lines.append("- **Salary band:** not recommended (too little disclosed pay)")
    if band.note:
        lines.append(f"  - {band.note}")
    lines.append(f"- **Lead the job description with:** {', '.join(r.lead_skills) or 'n/a'}")

    lines += ["", "## Run notes", ""]
    if n.questions_asked:
        lines.append("**Clarifying questions**")
        lines += [f"- Q: {q.question}  \n  A: {q.answer}" for q in n.questions_asked]
    else:
        lines.append("**Clarifying questions:** none needed")
    lines += ["", f"**Postings:** {n.postings_fetched} fetched, {n.duplicates_removed} duplicates removed, "
                  f"{n.irrelevant_removed} off-target titles removed, **{n.postings_analysed} analysed**", "",
              "**Search attempts**"]
    for a in n.search_attempts:
        lines.append(f"- Attempt {a.attempt}: {', '.join(a.title_variants)} | {a.where or 'whole country'} "
                     f"({a.country.upper()}) | last {a.max_days_old} days"
                     + (f" | {a.change}" if a.change else ""))
    if n.assumptions:
        lines += ["", "**Assumptions**"] + [f"- {x}" for x in n.assumptions]
    if n.errors:
        lines += ["", "**Errors and warnings**"] + [f"- {x}" for x in n.errors]
    lines += ["", f"*Source: {n.data_source}. Generated {n.generated_at}.*", ""]
    return "\n".join(lines)
