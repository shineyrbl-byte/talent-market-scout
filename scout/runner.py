"""Shared helpers for starting and resuming a run (used by the CLI, the UI and tests)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph.types import Command

from .nodes import ScoutContext


@dataclass
class Step:
    """Either the run paused (interrupt is set) or it finished (state has the brief)."""
    interrupt: dict | None
    state: dict


def _step(graph, result: dict, config: dict) -> Step:
    pending = result.get("__interrupt__") if isinstance(result, dict) else None
    if pending:
        return Step(interrupt=pending[0].value, state=graph.get_state(config).values)
    return Step(interrupt=None, state=graph.get_state(config).values)


def start(graph, request: dict, thread_id: str, ctx: ScoutContext | None = None) -> Step:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    clean = {k: v for k, v in request.items() if v not in (None, "")}
    result = graph.invoke({"request": clean}, config, context=ctx or ScoutContext())
    return _step(graph, result, config)


def resume(graph, answer: Any, thread_id: str, ctx: ScoutContext | None = None) -> Step:
    """Resume a paused run on the same thread with the user's answer."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    result = graph.invoke(Command(resume=answer), config, context=ctx or ScoutContext())
    return _step(graph, result, config)


def save_outputs(state: dict, out_dir: str | Path, interactions: list[dict] | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(json.dumps(state["brief"], indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "brief.md").write_text(state["brief_markdown"], encoding="utf-8")
    (out / "postings.json").write_text(json.dumps(state.get("evidence", []), indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    (out / "interaction.json").write_text(json.dumps({
        "request": state.get("original_request"),
        "pauses": interactions or [],
        "questions_asked": state["brief"]["run_notes"]["questions_asked"],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
