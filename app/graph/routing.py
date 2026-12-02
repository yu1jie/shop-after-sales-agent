"""条件边：所有分流决策集中在这里，方便 review 和单测。"""
from __future__ import annotations

from ..schemas import State


def route_after_guard(state: State) -> str:
    return "handoff" if state.get("risk_level") == "L3" else "classify"


def route_after_classify(state: State) -> str:
    if state.get("risk_level") in ("L2", "L3"):
        return "handoff"
    if state.get("intent") == "sensitive":
        return "handoff"
    if state.get("needs_order") and not state.get("identity_verified"):
        return "verify_identity"
    return "retrieve"


def route_after_identity(state: State) -> str:
    return "retrieve" if state.get("identity_verified") else "ask_info"


def route_after_retrieve(state: State) -> str:
    # 只问税率、没给商品：检索照跑（Recall 可测），但答案走确定性追问，
    # 不让 compose 拿一条通用政策糊出一个税率。
    if state.get("rate_needs_product"):
        return "clarify"
    return "agent" if state.get("multi_hop") else "compose"


def route_after_gate(state: State) -> str:
    return "respond" if state.get("gate_decision") == "pass" else "handoff"
