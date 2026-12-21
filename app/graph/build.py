"""编译状态图，以及不依赖 langgraph 的顺序执行兜底。"""
from __future__ import annotations

from typing import Any
from ..schemas import State
from . import nodes, routing
from .pipeline import run_until_compose

_NODE_NAMES = ("normalize", "recall", "guard", "classify", "verify_identity", "ask_info",
               "retrieve", "agent", "compose", "gate", "respond", "handoff")
_EDGES = (("normalize", "recall"), ("recall", "guard"), ("agent", "compose"), ("compose", "gate"))
_COND = (
    ("guard", routing.route_after_guard, ("handoff", "classify")),
    ("classify", routing.route_after_classify, ("handoff", "verify_identity", "retrieve")),
    ("verify_identity", routing.route_after_identity, ("retrieve", "ask_info")),
    ("retrieve", routing.route_after_retrieve, ("agent", "clarify", "compose")),
    ("gate", routing.route_after_gate, ("respond", "handoff")),
)

def build_graph():
    from langgraph.graph import END, StateGraph
    g = StateGraph(State)
    for n in _NODE_NAMES:
        g.add_node(n, getattr(nodes, n))
    g.add_node("clarify", nodes.clarify_invoice_rate)
    g.set_entry_point("normalize")
    for s, d in _EDGES:
        g.add_edge(s, d)
    for s, fn, ts in _COND:
        g.add_conditional_edges(s, fn, {t: t for t in ts})
    for term in ("clarify", "respond", "ask_info", "handoff"):
        g.add_edge(term, END)
    return g.compile()

def run_sequential(payload: dict[str, Any]) -> dict:
    state = run_until_compose(payload)
    if state.get("final_answer"):
        return state
    for fn in (nodes.compose, nodes.gate):
        state.update(fn(state))
    state.update((nodes.respond if state.get("gate_decision") == "pass" else nodes.handoff)(state))
    return state

def run(state: dict[str, Any]) -> dict:
    try:
        import langgraph  # noqa: F401
    except ImportError:
        return run_sequential(state)
    return build_graph().invoke(state)
