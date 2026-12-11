"""Minimal web UI (Streamlit). Run with:  streamlit run app.py

The UI is a thin layer over the same graph as the CLI: it starts a run, and when the
run pauses it shows the questions (or the plan), then resumes the same thread with
Command(resume=...).
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

load_dotenv()
try:  # Streamlit Community Cloud: copy secrets into env vars
    for k, v in st.secrets.items():
        if isinstance(v, str):
            os.environ.setdefault(k, v)
except Exception:
    pass

from scout import ScoutContext, build_graph  # noqa: E402
from scout.config import get_settings  # noqa: E402
from scout.memory import load_prefs  # noqa: E402
from scout.runner import resume, start  # noqa: E402

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="centered")


@st.cache_resource
def get_graph():
    d = Path(".scout")
    d.mkdir(exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(d / "checkpoints.sqlite", check_same_thread=False))
    store = SqliteStore(sqlite3.connect(d / "store.sqlite", check_same_thread=False, isolation_level=None))
    store.setup()
    return build_graph(checkpointer=saver, store=store), store


graph, store = get_graph()
ss = st.session_state
ss.setdefault("thread_id", None)
ss.setdefault("step", None)
ss.setdefault("ctx", ScoutContext())

st.title("🔎 Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed market brief from live Adzuna postings.")

s = get_settings()
if not (s.adzuna_app_id and s.adzuna_app_key):
    st.error("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set. Add them to .env (or Streamlit secrets).")
    st.stop()


def run_safely(fn, *args):
    try:
        with st.spinner("Working: planning, searching Adzuna and analysing postings..."):
            ss.step = fn(graph, *args)
    except Exception as e:  # never show a raw traceback to the user
        st.error(f"The run failed: {e}")


# ------------------------------------------------------------------ request form
with st.sidebar:
    st.subheader("New request")
    user_id = st.text_input("Your name or email (remembers your currency/period)", value="default")
    prefs = load_prefs(store, user_id)
    if prefs:
        st.caption(f"Saved preferences: {prefs}")
    with st.form("request"):
        role = st.text_input("Role*", placeholder="e.g. Data Analyst")
        location = st.text_input("Location*", placeholder="e.g. Bangalore")
        seniority = st.text_input("Seniority", placeholder="optional, e.g. senior")
        work_mode = st.selectbox("Work mode", ["", "remote", "hybrid", "on-site"])
        currency = st.text_input("Currency", placeholder="optional, e.g. INR")
        pay_period = st.selectbox("Pay period", ["", "annual", "monthly", "hourly"])
        details = st.text_area("Other details", placeholder="optional")
        review = st.checkbox("Let me review the search plan before fetching")
        submitted = st.form_submit_button("Scout the market", type="primary")
    if submitted:
        if not role.strip() and not location.strip():
            st.warning("Enter at least a role or a location.")
        else:
            ss.thread_id = str(uuid.uuid4())
            ss.ctx = ScoutContext(user_id=user_id, review_plan=review)
            req = {"role": role, "location": location, "seniority": seniority, "work_mode": work_mode,
                   "currency": currency.upper() or None, "pay_period": pay_period or None, "details": details}
            run_safely(start, req, ss.thread_id, ss.ctx)

step = ss.step
if step is None:
    st.info("Fill in the request on the left. Try a vague one like **Engineer, Texas** to see the agent ask questions.")
    st.stop()

# ------------------------------------------------------------------ pauses
if step.interrupt and step.interrupt["type"] == "clarify":
    p = step.interrupt
    st.subheader(f"A few questions first (round {p['round']})")
    with st.form(f"clarify-{ss.thread_id}-{p['round']}"):
        answers = [st.text_input(q, key=f"q{p['round']}-{i}") for i, q in enumerate(p["questions"])]
        if st.form_submit_button("Continue", type="primary"):
            run_safely(resume, answers, ss.thread_id, ss.ctx)
            st.rerun()
    st.stop()

if step.interrupt and step.interrupt["type"] == "review_plan":
    plan = step.interrupt["plan"]
    st.subheader("Review the search plan")
    with st.form(f"plan-{ss.thread_id}"):
        titles = st.text_area("Job titles (one per line)", "\n".join(plan["title_variants"]))
        where = st.text_input("Where (blank = whole country)", plan["where"])
        days = st.number_input("Max days old", 7, 120, int(plan["max_days_old"]))
        st.caption(f"Country: {plan['country'].upper()} · target ~{plan['target_postings']} postings")
        c1, c2 = st.columns(2)
        approve = c1.form_submit_button("Approve as is", type="primary")
        edit = c2.form_submit_button("Use my edits")
    if approve:
        run_safely(resume, {"action": "approve"}, ss.thread_id, ss.ctx)
        st.rerun()
    if edit:
        edits = {"title_variants": [t for t in titles.splitlines() if t.strip()], "where": where,
                 "max_days_old": int(days)}
        run_safely(resume, {"action": "edit", "plan": edits}, ss.thread_id, ss.ctx)
        st.rerun()
    st.stop()

# ------------------------------------------------------------------ result
state = step.state
if "brief" not in state:
    st.warning("The run ended without a brief. Check the logs.")
    st.stop()
st.markdown(state["brief_markdown"])
c1, c2, c3 = st.columns(3)
c1.download_button("Brief (Markdown)", state["brief_markdown"], "brief.md")
c2.download_button("Brief (JSON)", json.dumps(state["brief"], indent=2, ensure_ascii=False), "brief.json")
c3.download_button("Postings analysed", json.dumps(state.get("evidence", []), indent=2, ensure_ascii=False),
                   "postings.json")
with st.expander("Postings behind the numbers"):
    for p in state.get("evidence", [])[:200]:
        st.markdown(f"- [{p['title']}]({p['url']}) · {p['company']} · {p['location']}")
