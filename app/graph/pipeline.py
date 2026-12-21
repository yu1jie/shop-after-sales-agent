"""流式执行：把状态图拆成「前置 → 生成 → 后置」三段。

闸门在流结束后才判定：不通过则发 replace 事件整段替换为转人工话术。
"""
from __future__ import annotations

from typing import Any

from ..schemas import State
from . import nodes, routing

def _step(state: dict, fn) -> dict:
    state.update(fn(state))
    return state

def run_until_compose(payload: dict[str, Any]) -> dict:
    """复刻 build.run_sequential 的边，截断在 compose 之前。"""
    state: dict = dict(payload)

    _step(state, nodes.normalize)
    _step(state, nodes.recall)
    _step(state, nodes.guard)
    if routing.route_after_guard(state) == "handoff":
        return _step(state, nodes.handoff)

    _step(state, nodes.classify)
    if routing.route_after_classify(state) == "handoff":
        return _step(state, nodes.handoff)

    if routing.route_after_classify(state) == "verify_identity":
        _step(state, nodes.verify_identity)
        if routing.route_after_identity(state) == "ask_info":
            return _step(state, nodes.ask_info)

    _step(state, nodes.retrieve)
    route = routing.route_after_retrieve(state)
    if route == "agent":
        _step(state, nodes.agent)
    elif route == "clarify":
        return _step(state, nodes.clarify_invoice_rate)
    return state

def has_terminal_answer(state: State) -> bool:
    return bool(state.get("final_answer"))

def finish_after_stream(state: dict, draft: str, model_used: str) -> dict:
    """把流式拼出的草稿补进 state，再跑闸门与后置分流。"""
    state = dict(state)
    draft = nodes.fix_order_no(state, draft)
    state["draft_answer"] = draft
    state["citations"] = nodes.citation_ids(state, draft)
    state["model_used"] = model_used

    _step(state, nodes.gate)
    if routing.route_after_gate(state) == "respond":
        return _step(state, nodes.respond)
    return _step(state, nodes.handoff)
