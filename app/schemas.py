"""图状态与工具入参（Pydantic 校验）。"""
from __future__ import annotations

from typing import Literal, TypedDict, get_args

from pydantic import BaseModel, Field

Intent = Literal["return_policy", "return_eligibility", "logistics", "order_status", "product_attr",
                 "invoice", "promo", "address_change", "refund_dispute", "complaint", "sensitive", "other"]

RiskLevel = Literal["L0", "L1", "L2", "L3"]

INTENTS: list[str] = list(get_args(Intent))

_POLICY_FAQ = ["policy", "faq"]

# 意图 → 检索时的 doc_type 过滤
INTENT_DOC_FILTER: dict[str, list[str] | None] = {
    "return_policy": ["policy", "platform_rule", "faq"],
    "return_eligibility": ["policy", "platform_rule", "faq"],
    "logistics": _POLICY_FAQ,
    "order_status": ["faq"],
    "product_attr": ["product", "faq"],
    "invoice": _POLICY_FAQ,
    "promo": _POLICY_FAQ,
    "address_change": _POLICY_FAQ,
    "refund_dispute": _POLICY_FAQ,
    "complaint": _POLICY_FAQ,
    "sensitive": None,
    "other": None,
}

class State(TypedDict, total=False):
    # 会话
    session_id: str
    user_id: str
    raw_input: str
    normalized: str
    history_summary: str
    turn_count: int
    active_sku: str | None

    # 理解
    intent: str
    risk_level: RiskLevel
    needs_order: bool
    multi_hop: bool
    rate_needs_product: bool
    identity_verified: bool
    identity_failed: bool
    phone_tail: str
    pending_slot: str
    order_ctx: dict | None

    # 检索（retrieval_extra 必须声明：LangGraph 只透传 TypedDict 已有的字段）
    sub_queries: list[str]
    retrieved: list[dict]
    reranked: list[dict]
    retrieval_extra: str

    # 生成
    agent_trace: list[dict]
    draft_answer: str
    citations: list[str]
    confidence: float
    confidence_parts: dict

    # 决策
    gate_decision: Literal["pass", "low", "block"]
    handoff_reason: str | None
    final_answer: str
    ticket_id: str | None

    # 可观测
    latency_ms: int
    token_cost: float
    model_used: str

# ---------------- 工具入参 ----------------

_ORDER_NO_PATTERN = r"^[A-Z]{2}\d{8}\d{4}$"

class KBSearchArgs(BaseModel):
    query: str = Field(min_length=2, max_length=100)
    category: Literal["policy", "product", "faq", "platform_rule"] | None = None
    top_k: int = Field(default=5, ge=1, le=10)

class GetOrderArgs(BaseModel):
    order_no: str = Field(pattern=_ORDER_NO_PATTERN)
    phone_tail: str = Field(pattern=r"^\d{4}$")

class GetLogisticsArgs(BaseModel):
    order_no: str = Field(pattern=_ORDER_NO_PATTERN)

class CheckReturnEligibilityArgs(BaseModel):
    order_no: str = Field(pattern=_ORDER_NO_PATTERN)
    reason: Literal["no_reason", "quality", "wrong_item", "damaged"]
    category: Literal["apparel", "shoes", "food", "appliance", "other"] | None = None
    received_days: int | None = Field(default=None, ge=0, le=365)

class GetInvoiceInfoArgs(BaseModel):
    sku_id: str = Field(pattern=r"^SKU-[A-Z]\d{3}$")

class CreateTicketArgs(BaseModel):
    order_no: str | None = None
    issue_type: str = Field(min_length=2, max_length=30)
    summary: str = Field(min_length=2, max_length=200)
    priority: Literal["P0", "P1", "P2"] = "P2"

class HandoffArgs(BaseModel):
    reason: str = Field(min_length=2, max_length=100)
    summary: str = Field(min_length=2, max_length=200)
    priority: Literal["P0", "P1", "P2"] = "P1"
    order_no: str | None = None
