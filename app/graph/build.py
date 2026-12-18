"""编译状态图，以及不依赖 langgraph 的顺序执行兜底。"""
from __future__ import annotations

from typing import Any

from ..schemas import State
from . import nodes, routing
from .pipeline import run_until_compose

def build_graph():
    from langgraph.graph import END, StateGraph

    g = StateGraph(State)
    for name, fn in (("normalize", nodes.normalize), ("recall", nodes.recall),
                     ("guard", nodes.guard), ("classify", nodes.classify),
                     ("verify_identity", nodes.verify_identity),
                     ("ask_info", nodes.ask_info), ("retrieve", nodes.retrieve),
                     ("agent", nodes.agent), ("clarify", nodes.clarify_invoice_rate),
                     ("compose", nodes.compose), ("gate", nodes.gate),
                     ("respond", nodes.respond), ("handoff", nodes.handoff)):
        g.add_node(name, fn)

    g.set_entry_point("normalize")
    g.add_edge("normalize", "recall")
    g.add_edge("recall", "guard")
    g.add_conditional_edges("guard", routing.route_after_guard,
                            {"handoff": "handoff", "classify": "classify"})
    g.add_conditional_edges("classify", routing.route_after_classify,
                            {"handoff": "handoff", "verify_identity": "verify_identity",
                             "retrieve": "retrieve"})
    g.add_conditional_edges("verify_identity", routing.route_after_identity,
                            {"retrieve": "retrieve", "ask_info": "ask_info"})
    g.add_conditional_edges("retrieve", routing.route_after_retrieve,
                            {"agent": "agent", "clarify": "clarify", "compose": "compose"})
    g.add_edge("agent", "compose")
    g.add_edge("compose", "gate")
    g.add_conditional_edges("gate", routing.route_after_gate,
                            {"respond": "respond", "handoff": "handoff"})
    for terminal in ("clarify", "respond", "ask_info", "handoff"):
        g.add_edge(terminal, END)
    return g.compile()

def run_sequential(payload: dict[str, Any]) -> dict:
    """没装 langgraph 时的等价实现：复用流水线的前置段，只补后置。"""
    state = run_until_compose(payload)
    if state.get("final_answer"):
        return state
    state.update(nodes.compose(state))
    state.update(nodes.gate(state))
    state.update(nodes.respond(state) if state.get("gate_decision") == "pass" else nodes.handoff(state))
    return state

def run(state: dict[str, Any]) -> dict:
    try:
        import langgraph  # noqa: F401
    except ImportError:
        return run_sequential(state)
    return build_graph().invoke(state)
