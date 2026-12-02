"""图状态与工具入参的 Schema 定义。

原则：
    1. 状态字段全部可序列化，保证能落盘回放；
    2. 工具参数一律 Pydantic 校验，不让脏参数进业务层；
    3. 枚举集中在这里，避免散落在各节点。
"""
from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field

Intent = Literal[
    "return_policy", "return_eligibility", "logistics", "order_status",
    "product_attr", "invoice", "promo", "address_change",
    "refund_dispute", "complaint", "sensitive", "other",
]

RiskLevel = Literal["L0", "L1", "L2", "L3"]

INTENTS: list[str] = [
    "return_policy", "return_eligibility", "logistics", "order_status",
    "product_attr", "invoice", "promo", "address_change",
    "refund_dispute", "complaint", "sensitive", "other",
]

# 意图 → 检索时的 doc_type 过滤，减少跨域噪声
INTENT_DOC_FILTER: dict[str, list[str] | None] = {
    # return_policy 必须放开 faq：政策类问题最常见的问法恰恰写在 FAQ 里
    # （「退款多久到账」「7 天无理由怎么算时间」）。只留 policy 会把这些
    # 标准问题逼到「运费承担」「发票处理」这种词面相近但不相关的条款上。
    "return_policy": ["policy", "platform_rule", "faq"],
    "return_eligibility": ["policy", "platform_rule", "faq"],
    "logistics": ["policy", "faq"],
    "order_status": ["faq"],
    "product_attr": ["product", "faq"],
    "invoice": ["policy", "faq"],
    "promo": ["policy", "faq"],
    "address_change": ["policy", "faq"],
    "refund_dispute": ["policy", "faq"],
    "complaint": ["policy", "faq"],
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
    # 只问「专票几个点」但没给商品：税率按商品不同，不能瞎答，先追问商品
    rate_needs_product: bool
    identity_verified: bool
    order_ctx: dict | None

    # 检索
    sub_queries: list[str]
    retrieved: list[dict]
    reranked: list[dict]
    # 检索时额外拼进去的词（订单类目 / 同义词扩展）。
    # 必须在这里声明：LangGraph 只透传 TypedDict 里有的字段，
    # 在节点里 return 一个没声明过的 key 会被**静默丢弃**，
    # 下游 gate 拿不到它，agreement 就会用原句去比扩展后的检索结果。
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

class KBSearchArgs(BaseModel):
    query: str = Field(min_length=2, max_length=100)
    category: Literal["policy", "product", "faq", "platform_rule"] | None = None
    top_k: int = Field(default=5, ge=1, le=10)


class GetOrderArgs(BaseModel):
    order_no: str = Field(pattern=r"^[A-Z]{2}\d{8}\d{4}$")
    phone_tail: str = Field(pattern=r"^\d{4}$")


class GetLogisticsArgs(BaseModel):
    order_no: str = Field(pattern=r"^[A-Z]{2}\d{8}\d{4}$")


class CheckReturnEligibilityArgs(BaseModel):
    order_no: str = Field(pattern=r"^[A-Z]{2}\d{8}\d{4}$")
    reason: Literal["no_reason", "quality", "wrong_item", "damaged"]
    category: Literal["apparel", "shoes", "food", "appliance", "other"] | None = None
    received_days: int | None = Field(default=None, ge=0, le=365)


class GetInvoiceInfoArgs(BaseModel):
    """商品级开票能力查询。

    发票能不能开专票、开几个点，是**按商品**决定的：
    服饰 13%、食品 9%，代销/清仓商品只能开普票。
    所以必须带 SKU，不能只按政策回答。
    """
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
