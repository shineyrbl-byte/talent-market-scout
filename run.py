"""Command-line interface.

Examples
  python run.py --role "Data Analyst" --location "Bangalore"
  python run.py --role "Engineer" --location "Texas" --out samples/ambiguous_engineer_texas
  python run.py --role "Data Analyst" --location "Bangalore" --review-plan
  python run.py --resume <thread_id>          # continue a paused run in a new process

Checkpoints and long-term preferences live in .scout/ (SQLite), so a paused run
survives the process exiting and preferences survive across runs.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

from scout import ScoutContext, build_graph
from scout.config import get_settings
from scout.runner import Step, resume, save_outputs, start

DATA_DIR = Path(".scout")


def open_graph():
    DATA_DIR.mkdir(exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(DATA_DIR / "checkpoints.sqlite", check_same_thread=False))
    store = SqliteStore(sqlite3.connect(DATA_DIR / "store.sqlite", check_same_thread=False, isolation_level=None))
    store.setup()
    return build_graph(checkpointer=saver, store=store)


def ask_user(payload: dict):
    """Turn an interrupt payload into an answer by prompting on the terminal."""
    if payload["type"] == "clarify":
        print(f"\nThe agent needs a little more detail (round {payload['round']}):")
        answers = []
        for q in payload["questions"]:
            answers.append(input(f"  {q}\n  > ").strip())
        return answers
    if payload["type"] == "review_plan":
        plan = payload["plan"]
        print("\nProposed search plan:")
        print(json.dumps(plan, indent=2))
        choice = input("Approve? [Y]es / [e]dit: ").strip().lower()
        if choice.startswith("e"):
            titles = input(f"  Titles, comma separated [{', '.join(plan['title_variants'])}]: ").strip()
            where = input(f"  Where (blank = whole country) [{plan['where']}]: ")
            days = input(f"  Max days old [{plan['max_days_old']}]: ").strip()
            edits: dict = {}
            if titles:
                edits["title_variants"] = [t.strip() for t in titles.split(",")]
            if where != "":
                edits["where"] = where.strip()
            if days.isdigit():
                edits["max_days_old"] = int(days)
            return {"action": "edit", "plan": edits}
        return {"action": "approve"}
    raise ValueError(f"unknown pause type {payload['type']}")


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("--role")
    ap.add_argument("--location")
    ap.add_argument("--seniority")
    ap.add_argument("--work-mode", choices=["remote", "hybrid", "on-site"])
    ap.add_argument("--currency", help="e.g. INR, USD")
    ap.add_argument("--pay-period", choices=["annual", "monthly", "hourly"])
    ap.add_argument("--details", help="any other free-text details")
    ap.add_argument("--review-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--user", default="default", help="user id for long-term preferences")
    ap.add_argument("--resume", metavar="THREAD_ID", help="resume a paused run")
    ap.add_argument("--answers", help="JSON list of answers, for non-interactive runs")
    ap.add_argument("--out", help="folder to write brief.json, brief.md, postings.json")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    s = get_settings()
    if not (s.adzuna_app_id and s.adzuna_app_key):
        print("Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env (see .env.example).", file=sys.stderr)
        return 2

    graph = open_graph()
    ctx = ScoutContext(user_id=args.user, review_plan=args.review_plan)
    scripted = json.loads(args.answers) if args.answers else None
    pauses: list[dict] = []

    if args.resume:
        thread_id = args.resume
        values = graph.get_state({"configurable": {"thread_id": thread_id}})
        if not values.interrupts:
            print("That run is not paused.", file=sys.stderr)
            return 1
        step = Step(interrupt=values.interrupts[0].value, state=values.values)
    else:
        if not (args.role or args.location):
            ap.error("--role and --location are required (or use --resume)")
        thread_id = str(uuid.uuid4())
        request = {"role": args.role or "", "location": args.location or "", "seniority": args.seniority,
                   "work_mode": args.work_mode, "currency": args.currency, "pay_period": args.pay_period,
                   "details": args.details}
        print(f"Run {thread_id}: scouting '{args.role}' in '{args.location}'...")
        step = start(graph, request, thread_id, ctx)

    while step.interrupt:
        payload = step.interrupt
        if scripted and payload["type"] == "clarify":
            # --answers '["software","Austin"]' answers round 1;
            # --answers '[["software"],["Austin"]]' answers one round each.
            if isinstance(scripted[0], list):
                answer = scripted.pop(0)
            else:
                answer, scripted = scripted, []
            print(f"\nQuestions: {payload['questions']}\nScripted answers: {answer}")
        else:
            answer = ask_user(payload)
        pauses.append({"pause": payload, "answer": answer})
        print("Resuming...")
        step = resume(graph, answer, thread_id, ctx)

    print("\n" + step.state["brief_markdown"])
    out = args.out or f"runs/{thread_id[:8]}"
    save_outputs(step.state, out, pauses)
    print(f"Saved brief.json, brief.md, postings.json and interaction.json to {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
