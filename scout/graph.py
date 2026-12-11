r"""Graph wiring. Read this file to see the whole agent at a glance.

START -> intake --(clear?)--> clarify (interrupt) -> intake ...
                 \--> plan --(review?)--> review_plan (interrupt) -> scout
                                   \--> scout <-> tools (ToolNode, search_jobs)
scout -> consolidate --(enough?)--> broaden -> scout   (at most 2 times)
                     \--> compute_stats --Send x N--> extract_skills -> aggregate
aggregate -> write_brief -> END
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore

from . import nodes as n
from .state import ScoutState
from .tools import TOOLS


def build_graph(checkpointer: BaseCheckpointSaver | None = None, store: BaseStore | None = None):
    g = StateGraph(ScoutState, context_schema=n.ScoutContext)

    g.add_node("intake", n.intake)
    g.add_node("clarify", n.clarify)
    g.add_node("plan", n.plan)
    g.add_node("review_plan", n.review_plan)
    g.add_node("scout", n.scout)
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    g.add_node("consolidate", n.consolidate)
    g.add_node("broaden", n.broaden)
    g.add_node("compute_stats", n.compute_stats)
    g.add_node("extract_skills", n.extract_skills)
    g.add_node("aggregate", n.aggregate)
    g.add_node("write_brief", n.write_brief)

    g.add_edge(START, "intake")
    # Decision 1: is the request clear enough? If not, pause and ask.
    g.add_conditional_edges("intake", n.route_after_intake, ["clarify", "plan", "compute_stats"])
    g.add_edge("clarify", "intake")
    g.add_conditional_edges("plan", n.route_after_plan, ["review_plan", "scout"])
    g.add_edge("review_plan", "scout")
    # Tool-calling loop: the model keeps calling search_jobs until it is done.
    g.add_conditional_edges("scout", n.route_after_scout, ["tools", "consolidate"])
    g.add_edge("tools", "scout")
    # Decision 2: enough postings? If not, broaden and fetch again (max 2 times).
    g.add_conditional_edges("consolidate", n.route_after_consolidate, ["broaden", "compute_stats"])
    g.add_edge("broaden", "scout")
    # Map-reduce over batches with the Send API.
    g.add_conditional_edges("compute_stats", n.fan_out_batches, ["extract_skills", "aggregate"])
    g.add_edge("extract_skills", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer or InMemorySaver(), store=store)
