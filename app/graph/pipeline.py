"""流式执行：把状态图拆成「前置 → 生成 → 后置」三段。

为什么不直接 `invoke` 完整图再逐字 `yield`：
    那样首字延迟 = 全图耗时（检索 + 生成 + 校验全跑完才吐第一个字），
    用户要盯着 6-8 秒的白屏，等于没流式。

拆分的代价（面试要讲清楚）：
    gate 在流结束后才判定，被拦下的草稿已经发出去了，无法"撤回"。
    处理方式：生成完立即跑 gate，若不通过则发一条 `replace` 事件，
    让前端整段替换为转人工话术，同时把草稿写进审核队列。

前置阶段保持同步（SQLite + BM25 + 规则，毫秒级），
真正耗时的是 LLM 生成，所以只有那一段需要异步流。
"""
from __future__ import annotations

from typing import Any

from ..schemas import State
from . import nodes, routing


def _finish(state: dict, delta: dict) -> dict:
    state.update(delta)
    return state


def run_until_compose(payload: dict[str, Any]) -> dict:
    """复刻 build.run_sequential 的边，截断在 compose 之前。

    若提前命中转人工 / 需要补充身份信息，返回的 state 里已有 final_answer，
    调用方直接吐这段固定话术即可，不需要调模型。
    """
    state: dict = dict(payload)

    _finish(state, nodes.normalize(state))
    _finish(state, nodes.guard(state))
    if routing.route_after_guard(state) == "handoff":
        return _finish(state, nodes.handoff(state))

    _finish(state, nodes.classify(state))
    if routing.route_after_classify(state) == "handoff":
        return _finish(state, nodes.handoff(state))

    if routing.route_after_classify(state) == "verify_identity" or (
        state.get("needs_order") and not state.get("identity_verified")
    ):
        _finish(state, nodes.verify_identity(state))
        if routing.route_after_identity(state) == "ask_info":
            return _finish(state, nodes.ask_info(state))

    _finish(state, nodes.retrieve(state))
    route = routing.route_after_retrieve(state)
    if route == "agent":
        _finish(state, nodes.agent(state))
    elif route == "clarify":
        return _finish(state, nodes.clarify_invoice_rate(state))

    return state


def has_terminal_answer(state: State) -> bool:
    return bool(state.get("final_answer"))


def finish_after_stream(state: dict, draft: str, model_used: str) -> dict:
    """把流式拼出来的草稿补进 state，再跑闸门与后置分流。

    这一步和同步链路的 compose→gate→respond/handoff 完全等价，
    只是 compose 的结果来自"边收 token 边拼"而不是一次调用。
    """
    state = dict(state)
    state["draft_answer"] = draft
    state["citations"] = nodes.extract_citations(draft)
    state["model_used"] = model_used

    _finish(state, nodes.gate(state))
    if routing.route_after_gate(state) == "respond":
        return _finish(state, nodes.respond(state))
    return _finish(state, nodes.handoff(state))
