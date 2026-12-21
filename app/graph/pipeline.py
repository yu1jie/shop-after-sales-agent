"""流式执行：把状态图拆成「前置 → 生成 → 后置」三段。"""
from __future__ import annotations

from typing import Any
from ..schemas import State
from . import nodes, routing

def _step(state: dict, fn) -> dict:
    state.update(fn(state))
    return state

def run_until_compose(payload: dict[str, Any]) -> dict:
    state: dict = dict(payload)
    for fn in (nodes.normalize, nodes.recall, nodes.guard):
        _step(state, fn)
    if routing.route_after_guard(state) == "handoff":
        return _step(state, nodes.handoff)
    _step(state, nodes.classify)
    if (r := routing.route_after_classify(state)) == "handoff":
        return _step(state, nodes.handoff)
    if r == "verify_identity" and routing.route_after_identity(_step(state, nodes.verify_identity)) == "ask_info":
        return _step(state, nodes.ask_info)
    _step(state, nodes.retrieve)
    if (r := routing.route_after_retrieve(state)) == "agent":
        _step(state, nodes.agent)
    elif r == "clarify":
        return _step(state, nodes.clarify_invoice_rate)
    return state

def has_terminal_answer(state: State) -> bool: return bool(state.get("final_answer"))

def finish_after_stream(state: dict, draft: str, model_used: str) -> dict:
    state = dict(state)
    draft = nodes.fix_order_no(state, draft)
    state.update(draft_answer=draft, citations=nodes.citation_ids(state, draft), model_used=model_used)
    _step(state, nodes.gate)
    return _step(state, nodes.respond if routing.route_after_gate(state) == "respond" else nodes.handoff)
