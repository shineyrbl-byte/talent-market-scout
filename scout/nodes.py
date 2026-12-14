"""Graph nodes. Each node takes the state and returns only the keys it changes."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime
from langgraph.types import Send, interrupt

from . import analysis, llm, prompts
from . import salary as sal
from .config import ADZUNA_COUNTRIES, get_settings, guess_country
from .memory import load_prefs, save_prefs
from .render import render_markdown
from .schemas import (BatchSkillsOut, BriefDraft, ClarityCheck, HiringOutlook, Insight,
                      MarketBrief, PlanDraft, QARecord, Recommendations, RunNotes,
                      SalaryBand, SearchAttempt, TitleVariants, currency_for)
from .skills import count_once_per_posting
from .state import BatchInput, ScoutState
from .tools import TOOLS

log = logging.getLogger(__name__)
VAGUE_ANSWERS = {"", "idk", "i don't know", "dont know", "don't know", "not sure", "any",
                 "anything", "whatever", "no idea", "skip", "n/a", "na", "?"}


@dataclass
class ScoutContext:
    """Per-run configuration passed with graph.invoke(..., context=ScoutContext(...))."""
    user_id: str = "default"
    review_plan: bool = False   # second pause: let the user approve/edit the search plan


def _ctx(runtime: Runtime | None) -> ScoutContext:
    ctx = getattr(runtime, "context", None) if runtime else None
    return ctx if isinstance(ctx, ScoutContext) else ScoutContext()


def _store(runtime: Runtime | None):
    return getattr(runtime, "store", None) if runtime else None


# ============================================================================ 1. intake
def intake(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    s = get_settings()
    ctx = _ctx(runtime)
    req = dict(state.get("request") or {})
    rnd = state.get("clarify_round", 0)
    qa = state.get("clarifications", [])
    out: dict[str, Any] = {}
    notes: list[str] = []

    # First visit only: keep the raw request and apply / save long-term preferences.
    if rnd == 0 and not qa:
        out["original_request"] = dict(req)
        store = _store(runtime)
        prefs = load_prefs(store, ctx.user_id)
        for field in ("currency", "pay_period"):
            if req.get(field):
                continue
            if prefs.get(field):
                req[field] = prefs[field]
                notes.append(f"Used saved preference {field} = {prefs[field]}.")
        save_prefs(store, ctx.user_id, {"currency": (state.get("request") or {}).get("currency"),
                                        "pay_period": (state.get("request") or {}).get("pay_period")})

    role, location = (req.get("role") or "").strip(), (req.get("location") or "").strip()
    can_ask = rnd < s.max_clarify_rounds
    rounds_note = ("You may ask questions if needed." if can_ask else
                   "No more questions are allowed: set is_clear = true and record your best "
                   "interpretation in assumptions.")
    qa_text = "\n".join(f"Q: {x['question']}\nA: {x['answer'] or '(no answer)'}" for x in qa) or "(none)"
    try:
        check: ClarityCheck = llm.structured(ClarityCheck).invoke([
            SystemMessage(prompts.INTAKE.format(rounds_note=rounds_note)),
            HumanMessage(prompts.INTAKE_USER.format(
                request=json.dumps({k: v for k, v in req.items() if v}, ensure_ascii=False),
                qa=qa_text)),
        ])
    except Exception as e:  # LLM down or unusable: fall back to the raw request
        log.exception("intake LLM failed")
        out["errors"] = [f"intake: {e}"]
        answers = " ".join(x["answer"] for x in qa if x["answer"])
        check = ClarityCheck(is_clear=bool(role and location), role=role or "", location=location or "",
                             country=guess_country(f"{location} {answers}"), questions=[] if role and location else
                             ["What role are you hiring for, and in which city/country?"])

    # Deterministic guards on top of the model's judgement.
    questions = [q.strip() for q in check.questions if q.strip()][:3]
    if not role or not location:
        check.is_clear = False
        if not questions:
            questions = ["What role are you hiring for, and in which city/country?"]
    if check.is_clear and check.country is None:
        check.is_clear = False
        questions = questions or [f"Which country is '{check.location or location}' in?"]
    if not check.is_clear and not questions:
        questions = ["Could you be more specific about the role and the location?"]

    req.update({
        "role": check.role or role,
        "location": check.location or location,
        "country": check.country,
        "seniority": req.get("seniority") or check.seniority,
        "work_mode": req.get("work_mode") or check.work_mode,
    })
    req["currency"] = req.get("currency") or currency_for(check.country)
    req["pay_period"] = req.get("pay_period") or "annual"

    if not check.is_clear and can_ask:
        out.update(request=req, is_clear=False, pending_questions=questions)
    else:
        if not check.is_clear:
            notes.append(f"Request still ambiguous after {rnd} round(s) of questions; proceeding with "
                         f"best interpretation: '{req['role']}' in '{req['location']}'.")
        notes.extend(check.assumptions if check.is_clear or not can_ask else [])
        if req.get("country") is None:
            out["fatal_error"] = (f"Location '{req['location']}' is not covered by Adzuna "
                                  f"(supported: {', '.join(sorted(ADZUNA_COUNTRIES))}).")
        out.update(request=req, is_clear=True, pending_questions=[])
    if notes:
        out["assumptions"] = notes
    return out


def route_after_intake(state: ScoutState) -> str:
    if not state.get("is_clear"):
        return "clarify"
    if state.get("fatal_error"):
        return "compute_stats"          # nothing to search: go straight to a "no data" brief
    return "plan"


# ========================================================================= 2. clarify
def clarify(state: ScoutState) -> dict:
    """Human-in-the-loop pause.

    interrupt() saves the state through the checkpointer and stops the run. The caller
    resumes it with graph.invoke(Command(resume=answers), config) on the same thread_id;
    this node then *re-runs from the top* and interrupt() returns the answers. Because
    of that re-run, nothing with side effects (LLM calls, API calls) happens before
    interrupt(): the questions were already written to state by intake.
    """
    questions = state.get("pending_questions") or []
    answer = interrupt({"type": "clarify", "questions": questions,
                        "round": state.get("clarify_round", 0) + 1})
    return {
        "clarifications": _pair_answers(questions, answer),
        "clarify_round": state.get("clarify_round", 0) + 1,
        "pending_questions": [],
    }


def _pair_answers(questions: list[str], answer: Any) -> list[dict]:
    if isinstance(answer, dict):
        answers = [str(answer.get(q, answer.get(str(i), answer.get(i, "")))) for i, q in enumerate(questions)]
    elif isinstance(answer, (list, tuple)):
        answers = [str(a) for a in answer] + [""] * (len(questions) - len(answer))
    else:
        text = str(answer or "")
        if len(questions) == 1:
            answers = [text]
        else:  # one free-text reply to several questions
            return [{"question": " / ".join(questions), "answer": text.strip()}]
    pairs = []
    for q, a in zip(questions, answers):
        a = a.strip()
        pairs.append({"question": q, "answer": "" if a.lower() in VAGUE_ANSWERS else a})
    return pairs


# ============================================================================ 3. plan
def plan(state: ScoutState) -> dict:
    req = state["request"]
    try:
        draft: PlanDraft = llm.structured(PlanDraft).invoke([
            SystemMessage(prompts.PLAN),
            HumanMessage(prompts.PLAN_USER.format(
                role=req["role"], location=req["location"], country=req.get("country"),
                seniority=req.get("seniority") or "any", work_mode=req.get("work_mode") or "any",
                details=req.get("details") or "none")),
        ])
        errors: list[str] = []
    except Exception as e:
        log.exception("plan LLM failed")
        country_names = {"in": "india", "us": "united states", "gb": "united kingdom"}
        where = "" if req["location"].lower() in country_names.values() else req["location"]
        draft = PlanDraft(title_variants=[req["role"]], where=where, max_days_old=30, target_postings=100)
        errors = [f"plan: {e} (used a default plan)"]
    p = {**draft.model_dump(), "country": req["country"]}
    return {
        "plan": p, "attempt": 0, "tool_rounds": 0,
        "plan_history": [{**p, "attempt": 0, "change": "initial plan"}],
        "errors": errors,
    }


def route_after_plan(state: ScoutState, runtime: Runtime[ScoutContext]) -> str:
    return "review_plan" if _ctx(runtime).review_plan else "scout"


def review_plan(state: ScoutState) -> dict:
    """Optional second pause: the user approves or edits the search plan."""
    reply = interrupt({"type": "review_plan", "plan": state["plan"]})
    if not isinstance(reply, dict) or reply.get("action", "approve") == "approve":
        return {}
    edits = reply.get("plan") or {}
    p = dict(state["plan"])
    if isinstance(edits.get("title_variants"), list) and edits["title_variants"]:
        p["title_variants"] = [str(t).strip() for t in edits["title_variants"] if str(t).strip()][:5]
    if "where" in edits:
        p["where"] = str(edits["where"] or "")
    if "max_days_old" in edits:
        p["max_days_old"] = max(7, min(int(edits["max_days_old"]), 120))
    if "target_postings" in edits:
        p["target_postings"] = max(20, min(int(edits["target_postings"]), 500))
    if "title_only" in edits:
        p["title_only"] = bool(edits["title_only"])
    return {"plan": p, "plan_history": [{**p, "attempt": 0, "change": "edited by user"}],
            "assumptions": ["User edited the search plan before fetching."]}


# ============================================================ 4. scout (tool calling)
def scout(state: ScoutState) -> dict:
    """The model decides which search_jobs calls to make; ToolNode executes them."""
    if state.get("fatal_error"):
        return {}
    s = get_settings()
    p = state["plan"]
    new_msgs = []
    if not state.get("messages"):
        new_msgs = [
            SystemMessage(prompts.SCOUT.format(
                titles=", ".join(p["title_variants"]), country=p["country"], where=p["where"],
                max_days_old=p["max_days_old"], title_only=p["title_only"], target=p["target_postings"],
                max_pages=s.max_pages_per_call, rounds=s.max_tool_rounds)),
            HumanMessage("Gather the postings now."),
        ]
    try:
        ai = llm.with_tools(TOOLS).invoke(list(state.get("messages", [])) + new_msgs)
    except Exception as e:
        log.exception("scout LLM failed")
        # Fall back to calling the tool directly for each title, so a flaky model
        # does not cost us the data.
        ai = AIMessage(content=f"(model unavailable: {e}; searching every planned title)", tool_calls=[
            {"name": "search_jobs", "id": f"fallback-{state.get('attempt', 0)}-{i}",
             "args": {"what": t, "country": p["country"], "where": p["where"], "pages": 1,
                      "max_days_old": p["max_days_old"], "title_only": p["title_only"]}}
            for i, t in enumerate(p["title_variants"])])
    rounds = state.get("tool_rounds", 0) + (1 if getattr(ai, "tool_calls", None) else 0)
    return {"messages": new_msgs + [ai], "tool_rounds": rounds}


def route_after_scout(state: ScoutState) -> str:
    msgs = state.get("messages") or []
    last = msgs[-1] if msgs else None
    if (isinstance(last, AIMessage) and last.tool_calls and not state.get("fatal_error")
            and state.get("tool_rounds", 0) <= get_settings().max_tool_rounds):
        return "tools"
    return "consolidate"


# ===================================================================== 5. consolidate
def consolidate(state: ScoutState) -> dict:
    titles = state["plan"]["title_variants"]
    postings, stats = analysis.consolidate(state.get("raw_postings", []), titles)
    return {
        "postings": postings, "dedupe_stats": stats, "tool_rounds": 0,
        # clear the tool conversation: the next attempt starts a fresh one
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
    }


def route_after_consolidate(state: ScoutState) -> str:
    """Decision 2: enough postings, or broaden and fetch again (at most twice)."""
    s = get_settings()
    if state.get("fatal_error"):
        return "compute_stats"
    if len(state.get("postings", [])) >= s.min_postings:
        return "compute_stats"
    if state.get("attempt", 0) < s.max_broaden:
        return "broaden"
    return "compute_stats"


def broaden(state: ScoutState) -> dict:
    """Widen the search one rung at a time.

    Attempt 1: add synonym titles and double the date window.
    Attempt 2: drop the city (search the whole country) and use the maximum window.
    """
    req, p = state["request"], dict(state["plan"])
    attempt = state.get("attempt", 0) + 1
    found = len(state.get("postings", []))
    changes: list[str] = []
    out: dict[str, Any] = {}

    try:
        extra = llm.structured(TitleVariants).invoke([HumanMessage(prompts.BROADEN_TITLES.format(
            role=req["role"], titles=", ".join(p["title_variants"]), location=req["location"]))]).extra_titles
    except Exception as e:
        extra, out["errors"] = [], [f"broaden: {e}"]
    have = {t.lower() for t in p["title_variants"]}
    extra = [t for t in extra if t.strip() and t.lower() not in have][:4]
    if extra:
        p["title_variants"] = p["title_variants"] + extra
        changes.append(f"added titles {extra}")

    if attempt == 1:
        if p["max_days_old"] < 120:
            p["max_days_old"] = min(p["max_days_old"] * 2, 120)
            changes.append(f"widened window to {p['max_days_old']} days")
    else:
        if p["where"]:
            changes.append(f"widened location from '{p['where']}' to all of {p['country'].upper()}")
            p["where"] = ""
            out["location_widened"] = True
        if p["max_days_old"] < 120:
            p["max_days_old"] = 120
            changes.append("widened window to 120 days")
        if p.get("title_only"):
            p["title_only"] = False
            changes.append("matched titles anywhere in the ad")

    change = "; ".join(changes) or "no further way to broaden"
    out.update({
        "plan": p, "attempt": attempt,
        "plan_history": [{**p, "attempt": attempt, "change": change}],
        "assumptions": [f"Search attempt {attempt - 1} found only {found} relevant postings "
                        f"(minimum {get_settings().min_postings}); attempt {attempt} broadened: {change}."],
    })
    return out


# ======================================================================= 6. analysis
def compute_stats(state: ScoutState) -> dict:
    """Deterministic demand and pay statistics. Skills are added after the batches."""
    req = state.get("request", {})
    postings = state.get("postings", [])
    currency = req.get("currency") or currency_for(req.get("country")) or "USD"
    market_currency = currency_for(req.get("country"))
    notes = []
    if market_currency and currency != market_currency:
        notes.append(f"Adzuna reports {req.get('country', '').upper()} pay in {market_currency}; "
                     f"requested {currency} is not converted (no FX source), so pay is shown in {market_currency}.")
        currency = market_currency
    period = req.get("pay_period") or "annual"
    if period not in ("annual", "monthly", "hourly"):
        period = "annual"
    comp = sal.summarise(postings, currency, period)
    stats = {
        "demand": analysis.demand_stats(postings, datetime.now(timezone.utc)),
        "compensation": comp,
        "skills": {"postings_with_skills": 0, "top_skills": []},
        "location_widened": bool(state.get("location_widened")),
    }
    out: dict[str, Any] = {"stats": stats, "evidence": analysis.postings_index(postings, currency)}
    if comp["excluded"].get("predicted"):
        notes.append(f"Excluded {comp['excluded']['predicted']} salaries that Adzuna predicted rather than "
                     "the employer stating them.")
    conv = {k: v for k, v in comp["detected_periods"].items() if k != "annual"}
    if conv:
        notes.append(f"Converted non-annual pay to annual first: {conv} (hourly x2080, daily x260, monthly x12).")
    if comp["excluded"].get("implausible"):
        notes.append(f"Dropped {comp['excluded']['implausible']} implausible salary values.")
    if notes:
        out["assumptions"] = notes
    return out


def fan_out_batches(state: ScoutState):
    """Send API: one extract_skills branch per batch, run in parallel."""
    postings = state.get("postings", [])
    if not postings:
        return "aggregate"
    size = max(1, get_settings().batch_size)
    return [Send("extract_skills", {"batch_id": i // size, "postings": postings[i:i + size],
                                    "request": state["request"]})
            for i in range(0, len(postings), size)]


def extract_skills(batch: BatchInput) -> dict:
    ids = [p["id"] for p in batch["postings"]]
    text = "\n\n".join(
        f"[{p['id']}] {p.get('title', '')}\n{(p.get('description') or '')[:700]}" for p in batch["postings"])
    try:
        res: BatchSkillsOut = llm.structured(BatchSkillsOut).invoke([
            SystemMessage(prompts.EXTRACT_SKILLS),
            HumanMessage(prompts.EXTRACT_USER.format(role=batch["request"].get("role"), postings=text)),
        ])
        known = set(ids)
        by_posting = {i.posting_id: i.skills for i in res.items if i.posting_id in known}
        missing = len(known) - len(by_posting)
        err = f"batch {batch['batch_id']}: model skipped {missing} postings" if missing else None
    except Exception as e:
        log.exception("skill extraction failed for batch %s", batch["batch_id"])
        by_posting, err = {}, f"batch {batch['batch_id']}: skill extraction failed ({e})"
    out: dict[str, Any] = {"skill_results": [{"batch_id": batch["batch_id"], "by_posting": by_posting,
                                              "error": err}]}
    if err:
        out["errors"] = [err]
    return out


def aggregate(state: ScoutState) -> dict:
    merged: dict[str, list[str]] = {}
    for r in state.get("skill_results", []):
        merged.update(r["by_posting"])
    counts, _ = count_once_per_posting(merged)
    with_skills = sum(1 for v in merged.values() if v)
    stats = dict(state.get("stats") or {})
    stats["skills"] = analysis.skill_stats(counts, with_skills)
    return {"stats": stats}


# ===================================================================== 7. the brief
def _display_stats(stats: dict) -> dict:
    """The facts the LLM may use, with money pre-formatted so it can copy it exactly."""
    c = stats["compensation"]
    cur = c["currency"]
    comp = {k: c[k] for k in ("currency", "period", "postings_total", "postings_with_pay", "disclosure_share",
                              "spread_ratio")}
    comp["disclosure_percent"] = round(c["disclosure_share"] * 100)
    comp["display"] = {k: sal.fmt_money(c[k], cur) for k in ("median", "p25", "p75", "min", "max")}
    sk = stats["skills"]
    return {
        "demand": stats["demand"],
        "compensation": comp,
        "skills": {"postings_with_skills": sk["postings_with_skills"],
                   "top_skills": [{**t, "percent": round(t["share"] * 100)} for t in sk["top_skills"]]},
    }


def _numbers_in(obj: Any, acc: set[float]) -> set[float]:
    if isinstance(obj, bool):
        return acc
    if isinstance(obj, (int, float)):
        acc.add(float(obj))
        if 0 < obj <= 1:
            acc.update({round(obj * 100), round(obj * 100, 1)})
    elif isinstance(obj, str):
        for m in re.findall(r"\d+(?:\.\d+)?", obj.replace(",", "")):
            acc.add(float(m))
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers_in(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _numbers_in(v, acc)
    return acc


def ungrounded_numbers(text: str, allowed: set[float]) -> list[str]:
    """Numbers in the prose that are not in STATS (small counts 0-10 are allowed)."""
    bad = []
    for m in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        v = float(m.replace(",", ""))
        if v <= 10 or any(abs(v - a) <= 0.5 for a in allowed):
            continue
        bad.append(m)
    return bad


def write_brief(state: ScoutState) -> dict:
    req = state.get("request") or state.get("original_request") or {}
    stats = state["stats"]
    shown = _display_stats(stats)
    n = stats["demand"]["postings"]
    errors: list[str] = []
    notes: list[str] = []

    draft: BriefDraft | None = None
    if n > 0:
        allowed = _numbers_in(shown, set())
        extra = "".join(f", {k}: {req[k]}" for k in ("seniority", "work_mode") if req.get(k))
        context = (f"{n} relevant postings analysed; searched {len(state.get('plan_history', []))} "
                   f"plan version(s); location widened: {stats.get('location_widened')}")
        msgs = [SystemMessage(prompts.BRIEF), HumanMessage(prompts.BRIEF_USER.format(
            role=req.get("role"), location=req.get("location"), extra=extra, context=context,
            stats=json.dumps(shown, ensure_ascii=False, indent=1)))]
        for attempt in range(2):
            try:
                draft = llm.structured(BriefDraft).invoke(msgs)
            except Exception as e:
                log.exception("brief LLM failed")
                errors.append(f"write_brief: {e} (used a template brief)")
                draft = None
                break
            text = draft.summary + " " + " ".join(i.finding for i in draft.insights) + " " + draft.outlook_reason
            bad = ungrounded_numbers(text, allowed)
            if not bad:
                break
            if attempt == 0:  # one corrective retry
                msgs = msgs + [HumanMessage(f"These numbers are not in STATS: {bad}. Rewrite using only STATS numbers.")]
            else:
                notes.append(f"Brief text contains numbers not found in STATS: {bad}. Verify before sharing.")

    if draft is None:
        draft = _template_draft(req, stats)

    brief = _assemble(req, state, stats, draft, notes, errors)
    md = render_markdown(brief)
    return {"brief": brief.model_dump(), "brief_markdown": md, "errors": errors}


def _template_draft(req: dict, stats: dict) -> BriefDraft:
    """Used when there are no postings or the LLM is unavailable."""
    d, c, k = stats["demand"], stats["compensation"], stats["skills"]
    n = d["postings"]
    role, loc = req.get("role", "the role"), req.get("location", "the location")
    top = [t["skill"] for t in k["top_skills"][:5]] or [role]
    if n == 0:
        return BriefDraft(
            summary=f"No relevant live postings were found for {role} in {loc}, even after broadening. "
                    "Either the role is very niche here or it is advertised under different titles.",
            insights=[{"finding": "No relevant postings were found, so demand cannot be measured.",
                       "evidence": "demand_volume"},
                      {"finding": "No disclosed pay was available.", "evidence": "pay_disclosure"}],
            recommended_title=role, lead_skills=top, hiring_outlook="Hard to fill",
            outlook_reason="No live postings found: treat as a scarce/niche profile until checked manually.")
    ins = [{"finding": f"{n} relevant postings from {d['unique_employers']} employers.", "evidence": "demand_volume"},
           {"finding": f"{round(c['disclosure_share'] * 100)}% of postings disclose pay.", "evidence": "pay_disclosure"}]
    if c["median"]:
        ins.append({"finding": f"Median disclosed pay is {sal.fmt_money(c['median'], c['currency'])} ({c['period']}).",
                    "evidence": "salary"})
    return BriefDraft(
        summary=f"{n} relevant postings for {role} in {loc} were analysed. (Template summary: the language model was unavailable.)",
        insights=ins, recommended_title=role, lead_skills=top,
        hiring_outlook="Competitive" if n >= analysis.HIGH_N else "Favourable",
        outlook_reason="Template rule based on posting volume only; review manually.")


def _assemble(req: dict, state: ScoutState, stats: dict, draft: BriefDraft,
              notes: list[str], errors: list[str]) -> MarketBrief:
    c = stats["compensation"]
    insights = []
    for i in draft.insights:
        support, tag, why = analysis.support_and_confidence(i.evidence, stats)
        insights.append(Insight(finding=i.finding, evidence=i.evidence, confidence=tag,
                                postings_behind_it=support, confidence_reason=why))

    top_names = {t["skill"].lower(): t["skill"] for t in stats["skills"]["top_skills"]}
    lead = [top_names[x.lower()] for x in draft.lead_skills if x.lower() in top_names]
    if not lead:
        lead = [t["skill"] for t in stats["skills"]["top_skills"][:5]]

    n_pay = c["postings_with_pay"]
    low, high, band_note = c["p25"], c["p75"], None
    if n_pay == 0:
        band_note = "No postings disclosed pay; no band can be recommended from this data."
    elif n_pay < analysis.PAY_MEDIUM_N:
        # A quartile range from a handful of ads is noise, so we don't recommend one.
        low = high = None
        band_note = (f"Only {n_pay} postings disclosed pay (median {sal.fmt_money(c['median'], c['currency'])}): "
                     f"too few to recommend a band. Benchmark pay separately before quoting a number.")
    band = SalaryBand(currency=c["currency"], period=c["period"], low=low, high=high,
                      median=c["median"], based_on_postings=n_pay, note=band_note)

    ds = state.get("dedupe_stats") or {"fetched": 0, "duplicates_removed": 0, "irrelevant_removed": 0}
    s = get_settings()
    attempts = [SearchAttempt(attempt=h["attempt"], title_variants=h["title_variants"], country=h["country"],
                              where=h["where"], max_days_old=h["max_days_old"], title_only=h["title_only"],
                              change=h.get("change")) for h in state.get("plan_history", [])]
    all_errors = list(dict.fromkeys(state.get("errors", []) + errors))
    if state.get("fatal_error"):
        all_errors.insert(0, state["fatal_error"])
    return MarketBrief(
        role=req.get("role", ""), location=req.get("location", ""),
        summary=draft.summary, insights=insights,
        recommendations=Recommendations(job_title=draft.recommended_title, salary_band=band, lead_skills=lead),
        hiring_outlook=HiringOutlook(rating=draft.hiring_outlook, reason=draft.outlook_reason),
        run_notes=RunNotes(
            questions_asked=[QARecord(question=q["question"], answer=q["answer"] or "(no answer)")
                             for q in state.get("clarifications", [])],
            postings_fetched=ds["fetched"], duplicates_removed=ds["duplicates_removed"],
            irrelevant_removed=ds["irrelevant_removed"], postings_analysed=stats["demand"]["postings"],
            search_attempts=attempts, broadened=state.get("attempt", 0) > 0,
            below_target=stats["demand"]["postings"] < s.min_postings,
            assumptions=list(dict.fromkeys(state.get("assumptions", []) + notes)),
            errors=all_errors,
            data_source="Adzuna Jobs API (live postings; pay figures exclude Adzuna-predicted salaries)",
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ),
    )
