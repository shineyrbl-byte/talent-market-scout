"""Offline fakes: a scripted chat model and a fake Adzuna HTTP endpoint.

They let the whole graph run in tests without API keys, so every edge case
(ambiguity, few postings, >200 postings, messy pay, API errors) is reproducible.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from scout.schemas import (BatchSkillsOut, BriefDraft, ClarityCheck, PlanDraft, PostingSkillsOut,
                           TitleVariants)

COUNTRIES = {"bangalore": "in", "bengaluru": "in", "mumbai": "in", "goa": "in", "india": "in",
             "texas": "us", "austin": "us", "houston": "us", "london": "gb", "reykjavik": None}
SKILL_WORDS = ["SQL", "Python", "Excel", "Power BI", "Tableau", "Postgres", "PostgreSQL", "AWS",
               "Java", "React", "AutoCAD", "Statistics"]


def _text(msgs: list[BaseMessage]) -> str:
    return "\n".join(str(m.content) for m in msgs)


class FakeLLM:
    """Behaves like a chat model for with_structured_output() and bind_tools()."""

    def __init__(self, fail: set[str] | None = None, bad_numbers: bool = False, malformed_once: set[str] | None = None):
        self.fail = fail or set()                 # schema names that always raise
        self.malformed_once = malformed_once or set()  # schema names that return None once
        self.bad_numbers = bad_numbers
        self.calls: dict[str, int] = {}

    # ---------------------------------------------------------------- structured
    def with_structured_output(self, schema):
        def run(msgs):
            name = schema.__name__
            self.calls[name] = self.calls.get(name, 0) + 1
            if name in self.fail:
                raise RuntimeError(f"fake failure for {name}")
            if name in self.malformed_once and self.calls[name] == 1:
                return None
            return getattr(self, f"_{name}")(msgs)
        return RunnableLambda(run)

    def _ClarityCheck(self, msgs) -> ClarityCheck:
        sys_text, user = str(msgs[0].content), str(msgs[-1].content)
        req = json.loads(re.search(r"Hiring request:\n(.*)\n\nClarifying", user, re.S).group(1))
        answers = re.findall(r"A: (.*)", user)
        answered = [a for a in answers if a and a != "(no answer)"]
        role, loc = req.get("role", ""), req.get("location", "")
        no_more = "No more questions" in sys_text
        if role.lower() == "engineer" and not answered:
            return ClarityCheck(is_clear=no_more, role="Software Engineer" if no_more else role,
                                location="Austin" if no_more else loc, country="us",
                                questions=["Which kind of engineer: software, civil or mechanical?",
                                           "All of Texas or a specific city such as Austin or Houston?"],
                                assumptions=["Assumed software engineer in Austin."] if no_more else [])
        if answered:
            a = " ".join(answered).lower()
            role = "Software Engineer" if "software" in a else "Civil Engineer" if "civil" in a else role
            loc = "Austin" if "austin" in a else loc
        country = COUNTRIES.get(loc.lower(), "in" if loc else None)
        return ClarityCheck(is_clear=bool(role and loc) and country is not None, role=role, location=loc,
                            country=country, questions=[] if country else ["Which country?"],
                            assumptions=[f"Interpreted location as {loc}."])

    def _PlanDraft(self, msgs) -> PlanDraft:
        role = re.search(r"Role: (.*)", str(msgs[-1].content)).group(1).strip()
        loc = re.search(r"Location: (.*?) \(", str(msgs[-1].content)).group(1).strip()
        return PlanDraft(title_variants=[role, f"{role} Associate"], where=loc, max_days_old=30,
                         target_postings=100, title_only=True)

    def _TitleVariants(self, msgs) -> TitleVariants:
        role = re.search(r"Role: (.*)", str(msgs[-1].content)).group(1).strip()
        return TitleVariants(extra_titles=[f"Junior {role}"])

    def _BatchSkillsOut(self, msgs) -> BatchSkillsOut:
        user = str(msgs[-1].content)
        items = []
        for pid, body in re.findall(r"\[([^\]]+)\] (.*?)(?=\n\n\[|\Z)", user, re.S):
            skills = [w for w in SKILL_WORDS if re.search(rf"\b{re.escape(w)}\b", body)]
            items.append(PostingSkillsOut(posting_id=pid, skills=skills))
        return BatchSkillsOut(items=items)

    def _BriefDraft(self, msgs) -> BriefDraft:
        stats = json.loads(str(msgs[1].content).split("STATS (JSON):\n", 1)[1])
        n = stats["demand"]["postings"]
        skills = [t["skill"] for t in stats["skills"]["top_skills"][:3]] or ["SQL"]
        retry = any("not in STATS" in str(m.content) for m in msgs)
        fake_num = " Demand grew 4567 percent." if self.bad_numbers and not retry else ""
        return BriefDraft(
            summary=f"There are {n} relevant postings.{fake_num}",
            insights=[{"finding": f"{n} postings found.", "evidence": "demand_volume"},
                      {"finding": f"Median pay is {stats['compensation']['display']['median']}.", "evidence": "salary"},
                      {"finding": f"Top skill is {skills[0]}.", "evidence": "skills"}],
            recommended_title="Data Analyst", lead_skills=skills + ["Made-up Skill"],
            hiring_outlook="Competitive", outlook_reason="Many employers are hiring.")

    # ---------------------------------------------------------------- tools
    def bind_tools(self, tools):
        def run(msgs):
            self.calls["tools"] = self.calls.get("tools", 0) + 1
            if "tools" in self.fail:
                raise RuntimeError("fake tool-model failure")
            if any(isinstance(m, ToolMessage) for m in msgs):
                return AIMessage(content="Done gathering.")
            sys_text = str(msgs[0].content)
            titles = re.search(r"- titles: (.*)", sys_text).group(1).split(", ")
            country = re.search(r"- country: (.*)", sys_text).group(1).strip()
            where = re.search(r'- where: "(.*)"', sys_text).group(1)
            days = int(re.search(r"- max_days_old: (\d+)", sys_text).group(1))
            return AIMessage(content="", tool_calls=[
                {"name": "search_jobs", "id": f"call_{i}_{self.calls['tools']}",
                 "args": {"what": t, "country": country, "where": where, "pages": 4, "max_days_old": days}}
                for i, t in enumerate(titles)])
        return RunnableLambda(run)


# ============================================================== fake Adzuna API
class FakeResponse:
    def __init__(self, status: int, payload: dict | None = None, headers: dict | None = None):
        self.status_code, self._payload, self.headers = status, payload or {}, headers or {}
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload


def make_posting(i: int, what: str, where: str, salary: Any = "annual", predicted: bool = False) -> dict:
    now = datetime.now(timezone.utc)
    sal: dict[str, Any] = {}
    if salary == "annual":
        sal = {"salary_min": 600000 + (i % 10) * 50000, "salary_max": 900000 + (i % 10) * 50000}
    elif salary == "monthly":
        sal = {"salary_min": 50000, "salary_max": 70000}
    elif salary == "hourly":
        sal = {"salary_min": 40, "salary_max": 50}
    skills = ["SQL, Python and Excel", "Postgres and Power BI", "PostgreSQL, Tableau", "Excel, statistics"][i % 4]
    return {
        "id": f"{abs(hash((what, where))) % 10**6}-{i}", "title": what.title() if i % 7 else f"Senior {what.title()}",
        "company": {"display_name": f"Company {i % 500}"}, "location": {"display_name": where or "Country"},
        "created": (now - timedelta(days=i % 40)).isoformat().replace("+00:00", "Z"),
        "description": f"We need {skills}. Join our team as {what}.",
        "redirect_url": f"https://example.org/{i}", "salary_is_predicted": "1" if predicted else "0",
        "contract_time": "full_time", **sal,
    }


class FakeAdzuna:
    """Fake requests.get. `volume(what, where, days)` returns how many postings exist."""

    def __init__(self, volume, salary_mode=lambda i: "annual", fail_first: int = 0, status: int = 200):
        self.volume, self.salary_mode = volume, salary_mode
        self.fail_first, self.status = fail_first, status
        self.calls = 0

    def __call__(self, url, params=None, timeout=None):
        self.calls += 1
        if self.status != 200:
            return FakeResponse(self.status)
        if self.calls <= self.fail_first:
            return FakeResponse(429, headers={"Retry-After": "1"})
        what = params.get("title_only") or params.get("what")
        where = params.get("where", "")
        page = int(url.rstrip("/").rsplit("/", 1)[1])
        total = self.volume(what, where, params.get("max_days_old"))
        start, end = (page - 1) * 50, min(page * 50, total)
        results = []
        for i in range(start, max(start, end)):
            mode = self.salary_mode(i)
            results.append(make_posting(i, what, where, salary=mode if mode != "predicted" else "annual",
                                        predicted=mode == "predicted"))
        return FakeResponse(200, {"results": results, "count": total})
