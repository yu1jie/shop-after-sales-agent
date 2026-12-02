"""编译图，以及不依赖 langgraph 的顺序执行兜底。

TODO(第 2 周): 用 interrupt 实现人工审核节点的暂停/恢复，
当前审核台走的是「先落库、人工后台改」的异步模式。
"""
from __future__ import annotations

from typing import Any

from ..schemas import State
from . import nodes, routing


def build_graph():
    from langgraph.graph import END, StateGraph

    graph = StateGraph(State)
    graph.add_node("normalize", nodes.normalize)
    graph.add_node("guard", nodes.guard)
    graph.add_node("classify", nodes.classify)
    graph.add_node("verify_identity", nodes.verify_identity)
    graph.add_node("ask_info", nodes.ask_info)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("agent", nodes.agent)
    graph.add_node("clarify", nodes.clarify_invoice_rate)
    graph.add_node("compose", nodes.compose)
    graph.add_node("gate", nodes.gate)
    graph.add_node("respond", nodes.respond)
    graph.add_node("handoff", nodes.handoff)

    graph.set_entry_point("normalize")
    graph.add_edge("normalize", "guard")
    graph.add_conditional_edges("guard", routing.route_after_guard,
                                {"handoff": "handoff", "classify": "classify"})
    graph.add_conditional_edges("classify", routing.route_after_classify,
                                {"handoff": "handoff", "verify_identity": "verify_identity",
                                 "retrieve": "retrieve"})
    graph.add_conditional_edges("verify_identity", routing.route_after_identity,
                                {"retrieve": "retrieve", "ask_info": "ask_info"})
    graph.add_conditional_edges("retrieve", routing.route_after_retrieve,
                                {"agent": "agent", "clarify": "clarify", "compose": "compose"})
    graph.add_edge("agent", "compose")
    graph.add_edge("clarify", END)
    graph.add_edge("compose", "gate")
    graph.add_conditional_edges("gate", routing.route_after_gate,
                                {"respond": "respond", "handoff": "handoff"})
    graph.add_edge("respond", END)
    graph.add_edge("ask_info", END)
    graph.add_edge("handoff", END)
    return graph.compile()


def _finish(state: dict, delta: dict) -> dict:
    state.update(delta)
    return state


def run_sequential(payload: dict[str, Any]) -> dict:
    """没装 langgraph 时的等价实现，逻辑与上面的边保持一致。"""
    state: dict = dict(payload)

    _finish(state, nodes.normalize(state))
    _finish(state, nodes.guard(state))

    if state.get("risk_level") == "L3" and state.get("handoff_reason"):
        return _finish(state, nodes.handoff(state))

    _finish(state, nodes.classify(state))

    if state.get("risk_level") in ("L2", "L3") or state.get("intent") == "sensitive":
        return _finish(state, nodes.handoff(state))

    if state.get("needs_order") and not state.get("identity_verified"):
        _finish(state, nodes.verify_identity(state))
        if not state.get("identity_verified"):
            return _finish(state, nodes.ask_info(state))

    _finish(state, nodes.retrieve(state))
    route = routing.route_after_retrieve(state)
    if route == "agent":
        _finish(state, nodes.agent(state))
    elif route == "clarify":
        return _finish(state, nodes.clarify_invoice_rate(state))

    _finish(state, nodes.compose(state))
    _finish(state, nodes.gate(state))

    if state.get("gate_decision") == "pass":
        return _finish(state, nodes.respond(state))
    return _finish(state, nodes.handoff(state))


def run(state: dict[str, Any]) -> dict:
    try:
        import langgraph  # noqa: F401
    except ImportError:
        return run_sequential(state)
    return build_graph().invoke(state)
