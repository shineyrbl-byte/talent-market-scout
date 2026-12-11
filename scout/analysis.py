"""Deterministic analysis: dedupe, relevance filtering, statistics and confidence.

All numbers that end up in the brief are computed here, in plain Python, from the
postings. The LLM is used only to *extract* skills from text and to *write* prose.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from . import salary as sal

SENIORITY_WORDS = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "head", "chief", "associate",
    "assistant", "intern", "trainee", "graduate", "entry", "level", "mid", "i", "ii", "iii", "iv",
    "of", "and", "the", "a", "an", "for", "in", "at", "with", "to", "-", "&",
}


def _tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9+#.]+", (text or "").lower())
    out = set()
    for t in toks:
        t = t.strip(".")
        if not t or t in SENIORITY_WORDS:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]  # crude singular: "analysts" -> "analyst"
        out.add(t)
    return out


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def is_relevant(title: str, title_variants: list[str]) -> bool:
    """Relevant if the posting title contains every core word of at least one variant."""
    tt = _tokens(title)
    for v in title_variants:
        core = _tokens(v)
        if core and core <= tt:
            return True
    return False


def consolidate(raw: list[dict], title_variants: list[str]) -> tuple[list[dict], dict[str, int]]:
    by_id: dict[str, dict] = {}
    for p in raw:
        pid = p.get("id") or ""
        if pid and pid not in by_id:
            by_id[pid] = p
    id_dupes = len(raw) - len(by_id)

    seen_fp: set[tuple] = set()
    unique: list[dict] = []
    for p in by_id.values():
        fp = (_norm(p.get("title", "")), _norm(p.get("company", "")), _norm(p.get("location", "")))
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        unique.append(p)
    fp_dupes = len(by_id) - len(unique)

    relevant = [p for p in unique if is_relevant(p.get("title", ""), title_variants)]
    return relevant, {
        "fetched": len(raw),
        "duplicates_removed": id_dupes + fp_dupes,
        "irrelevant_removed": len(unique) - len(relevant),
        "kept": len(relevant),
    }


def _parse_dt(s: str) -> datetime | None:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def demand_stats(postings: list[dict], now: datetime) -> dict[str, Any]:
    n = len(postings)
    ages = sorted(
        (now - d).days for d in (_parse_dt(p.get("created", "")) for p in postings) if d
    )
    employers = Counter(p.get("company") or "Unknown" for p in postings)
    known = Counter({k: v for k, v in employers.items() if k.lower() not in {"unknown", ""}})
    locations = Counter(p.get("location") or "Unknown" for p in postings)
    contract = Counter(p.get("contract_time") or "not stated" for p in postings)
    top5 = sum(v for _, v in known.most_common(5))
    return {
        "postings": n,
        "unique_employers": len(known),
        "top_employers": [{"name": k, "postings": v} for k, v in known.most_common(8)],
        "top5_employer_share": round(top5 / n, 3) if n else 0.0,
        "top_locations": [{"name": k, "postings": v} for k, v in locations.most_common(5)],
        "contract_time": dict(contract),
        "recency": {
            "dated_postings": len(ages),
            "median_age_days": ages[len(ages) // 2] if ages else None,
            "posted_last_7_days": sum(a <= 7 for a in ages),
            "posted_last_30_days": sum(a <= 30 for a in ages),
            "share_last_7_days": round(sum(a <= 7 for a in ages) / len(ages), 3) if ages else 0.0,
            "oldest_days": ages[-1] if ages else None,
        },
    }


def skill_stats(counts: Counter, postings_with_skills: int, top_n: int = 15) -> dict[str, Any]:
    return {
        "postings_with_skills": postings_with_skills,
        "top_skills": [
            {"skill": s, "postings": c,
             "share": round(c / postings_with_skills, 3) if postings_with_skills else 0.0}
            for s, c in counts.most_common(top_n)
        ],
    }


# ----------------------------------------------------------------- confidence rules
HIGH_N, MEDIUM_N = 50, 15        # postings behind a volume/skills insight
PAY_HIGH_N, PAY_MEDIUM_N = 30, 10  # postings with disclosed pay behind a salary insight
PAY_MAX_SPREAD = 2.0             # p75/p25 above this means pay is too mixed for "High"


def support_and_confidence(evidence: str, stats: dict[str, Any]) -> tuple[int, str, str]:
    """Return (postings behind it, confidence tag, reason) for an insight's evidence key."""
    d, c, k = stats["demand"], stats["compensation"], stats["skills"]
    if evidence == "salary":
        n, spread = c["postings_with_pay"], c.get("spread_ratio") or 99
        if n >= PAY_HIGH_N and spread <= PAY_MAX_SPREAD:
            tag, why = "High", f"{n} postings disclose pay and the middle 50% is tight (p75/p25 = {spread})"
        elif n >= PAY_MEDIUM_N:
            tag = "Medium"
            why = (f"{n} postings disclose pay but the range is wide (p75/p25 = {spread})"
                   if n >= PAY_HIGH_N else f"only {n} postings disclose pay")
        else:
            tag, why = "Low", f"only {n} postings disclose pay"
    elif evidence == "skills":
        n = k["postings_with_skills"]
        tag = "High" if n >= HIGH_N else "Medium" if n >= MEDIUM_N else "Low"
        why = f"skills extracted from {n} postings"
    else:  # demand_volume, recency, employers, locations, pay_disclosure, work_pattern
        n = d["postings"]
        tag = "High" if n >= HIGH_N else "Medium" if n >= MEDIUM_N else "Low"
        why = f"based on {n} relevant postings"

    if stats.get("location_widened") and tag == "High":
        tag, why = "Medium", why + "; capped at Medium because the search was widened beyond the requested location"
    return n, tag, why


def postings_index(postings: list[dict], currency: str) -> list[dict]:
    """A compact, traceable list of every posting analysed (saved next to the brief)."""
    out = []
    for p in postings:
        annual, period, why = sal.annualise(p, currency)
        out.append({
            "id": p.get("id"), "title": p.get("title"), "company": p.get("company"),
            "location": p.get("location"), "created": p.get("created"), "url": p.get("url"),
            "salary_annual": round(annual, 2) if annual else None,
            "salary_status": why, "salary_period_detected": period,
        })
    return out
