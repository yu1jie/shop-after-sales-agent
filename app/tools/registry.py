"""工具层：Agent 能碰到的所有业务动作都在这里，且只有这些。

设计约束：
    1. 每个工具必须 Pydantic 校验入参，脏参数不进入业务层；
    2. 工具描述里写清「正例 / 反例」，这是降低误调用的第一道手段；
    3. 工具只返回结构化事实，不生成自然语言，措辞统一由 compose 节点负责。
"""
from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, Callable, NamedTuple

from pydantic import BaseModel, ValidationError

from .. import config, db, schemas
from ..retrieval.pipeline import hybrid_search, rerank

TODAY = dt.date.today()


class ToolSpec(NamedTuple):
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable[[BaseModel], dict]


# ---------------------------------------------------------------- 知识检索

def _kb_search(args: schemas.KBSearchArgs) -> dict:
    docs = hybrid_search(args.query, top_k=max(args.top_k * 3, 10))
    if args.category:
        docs = [d for d in docs if d.get("doc_type") == args.category]
    docs = rerank(args.query, docs, top_k=args.top_k)
    return {
        "query": args.query,
        "count": len(docs),
        "hits": [
            {
                "chunk_id": d["chunk_id"],
                "doc_type": d.get("doc_type"),
                "title": d.get("title", ""),
                "text": d.get("text", ""),
                "score": d.get("rerank_score", 0.0),
            }
            for d in docs
        ],
    }


# ---------------------------------------------------------------- 订单 / 物流

def _get_order(args: schemas.GetOrderArgs) -> dict:
    order = db.one("SELECT * FROM orders WHERE order_no = ?", (args.order_no,))
    if not order:
        return {"found": False, "reason": "order_not_found"}
    if order["buyer_phone_tail"] != args.phone_tail:
        # 注意：不返回任何订单细节，避免撞库
        return {"found": False, "reason": "identity_mismatch"}

    product = db.one("SELECT * FROM products WHERE sku_id = ?", (order["sku_id"],))
    return {
        "found": True,
        "order_no": order["order_no"],
        "sku_id": order["sku_id"],
        "title": product["title"] if product else order["sku_id"],
        "category": product["category"] if product else "other",
        "qty": order["qty"],
        "amount_yuan": round(order["amount_cents"] / 100, 2),
        "status": order["status"],
        "paid_at": order["paid_at"],
        "shipped_at": order["shipped_at"],
        "received_at": order["received_at"],
        "carrier": order["carrier"],
        "tracking_no": order["tracking_no"],
        "received_days": (
            (TODAY - dt.date.fromisoformat(order["received_at"])).days
            if order["received_at"] else None
        ),
    }


def _get_logistics(args: schemas.GetLogisticsArgs) -> dict:
    order = db.one(
        "SELECT order_no, status, carrier, tracking_no, shipped_at FROM orders WHERE order_no = ?",
        (args.order_no,),
    )
    if not order:
        return {"found": False, "reason": "order_not_found"}
    if not order["tracking_no"]:
        return {"found": False, "reason": "not_shipped", "status": order["status"]}

    return {
        "found": True,
        "order_no": order["order_no"],
        "carrier": order["carrier"],
        "tracking_no": order["tracking_no"],
        "shipped_at": order["shipped_at"],
        "status": order["status"],
        "note": "物流轨迹需对接快递开放平台，初版仅返回运单信息",
    }


# ---------------------------------------------------------------- 售后资格

# 库里 category 存的是英文枚举，直接塞进中文答案会变成「food 类目不支持…」。
CATEGORY_CN = {
    "food": "食品",
    "shoes": "鞋靴",
    "apparel": "服饰",
    "appliance": "小家电",
    "digital": "数码",
    "other": "其他",
}


def _check_return_eligibility(args: schemas.CheckReturnEligibilityArgs) -> dict:
    order = db.one("SELECT * FROM orders WHERE order_no = ?", (args.order_no,))
    if not order:
        return {"eligible": False, "reason": "order_not_found"}

    category = args.category
    if not category:
        product = db.one("SELECT category FROM products WHERE sku_id = ?", (order["sku_id"],))
        category = product["category"] if product else "other"

    received_days = args.received_days
    if received_days is None:
        if not order["received_at"]:
            return {"eligible": False, "reason": "not_received", "received_days": None}
        received_days = (TODAY - dt.date.fromisoformat(order["received_at"])).days

    rules = db.rows(
        "SELECT * FROM return_rules WHERE reason_type = ? AND (category = ? OR category = 'all')",
        (args.reason, category),
    )
    if not rules:
        return {"eligible": False, "reason": "no_matching_rule", "received_days": received_days}

    # 具体类目优先于 all
    rule = sorted(rules, key=lambda r: 0 if r["category"] == category else 1)[0]

    if rule["window_days"] == 0:
        return {
            "eligible": False,
            "reason": "category_not_supported",
            "rule_id": rule["rule_id"],
            "received_days": received_days,
            "explain": f"{CATEGORY_CN.get(category, category)}类商品不支持该退换类型",
        }

    if received_days > rule["window_days"]:
        return {
            "eligible": False,
            "reason": "out_of_window",
            "rule_id": rule["rule_id"],
            "received_days": received_days,
            "window_days": rule["window_days"],
            "explain": f"已签收 {received_days} 天，超出 {rule['window_days']} 天窗口",
        }

    return {
        "eligible": True,
        "rule_id": rule["rule_id"],
        "received_days": received_days,
        "window_days": rule["window_days"],
        "shipping_payer": rule["shipping_payer"],
        "conditions": rule["conditions"],
        "explain": f"签收 {received_days} 天，在 {rule['window_days']} 天窗口内，运费由 {rule['shipping_payer']} 承担",
    }


# ---------------------------------------------------------------- 工单 / 转人工

def _next_ticket_id() -> str:
    n = db.one("SELECT COUNT(*) AS c FROM tickets")
    return f"T{dt.date.today():%Y%m%d}{int(n['c']) + 1:04d}"


def _create_ticket(args: schemas.CreateTicketArgs) -> dict:
    ticket_id = _next_ticket_id()
    db.execute(
        """INSERT INTO tickets (ticket_id, order_no, issue_type, summary, priority, status, created_at)
           VALUES (?, ?, ?, ?, ?, 'open', ?)""",
        (ticket_id, args.order_no, args.issue_type, args.summary, args.priority, TODAY.isoformat()),
    )
    return {"ticket_id": ticket_id, "priority": args.priority, "status": "open"}


def _handoff_to_human(args: schemas.HandoffArgs) -> dict:
    ticket_id = _next_ticket_id()
    db.execute(
        """INSERT INTO tickets (ticket_id, order_no, issue_type, summary, priority, status, created_at)
           VALUES (?, ?, ?, ?, ?, 'open', ?)""",
        (ticket_id, args.order_no, "转人工", args.summary, args.priority, TODAY.isoformat()),
    )
    return {
        "ticket_id": ticket_id,
        "priority": args.priority,
        "reason": args.reason,
        "sla_minutes": {"P0": 15, "P1": 60, "P2": 240}[args.priority],
    }


# ---------------------------------------------------------------- 发票
def _get_invoice_info(args: schemas.GetInvoiceInfoArgs) -> dict:
    """按 SKU 查开票能力：能不能开专票、税率几个点、不能开的原因。

    为什么不做成「一条通用政策」回答：同一个店铺里食品按 9%、服饰按 13%，
    代销和清仓商品供应商只给普票。用户问「能开 17 个点的专票吗」，
    正确答案取决于**他买的那个商品**，不是取决于店铺政策。
    """
    row = db.one(
        "SELECT sku_id, title, category, price_cents, invoice_special, tax_rate, invoice_note "
        "FROM products WHERE sku_id = ?",
        (args.sku_id,),
    )
    if not row:
        return {"found": False, "reason": "sku_not_found", "sku_id": args.sku_id}

    special = bool(row["invoice_special"])
    return {
        "found": True,
        "sku_id": row["sku_id"],
        "title": row["title"],
        "category": row["category"],
        "price_yuan": round(row["price_cents"] / 100, 2),
        "special_invoice": special,
        "tax_rate": int(row["tax_rate"]) if special else 0,
        "reason": (row["invoice_note"] or "") if not special else "",
        # 一句话事实，供 compose 直接引用；工具只给事实，措辞交给模型/模板
        "summary": (
            f"{row['title']}（{row['sku_id']}）可开增值税专用发票，税率 {row['tax_rate']}%"
            if special else
            f"{row['title']}（{row['sku_id']}）仅支持电子普通发票，不可开增值税专用发票"
            + (f"：{row['invoice_note']}" if row["invoice_note"] else "")
        ),
    }


# ---------------------------------------------------------------- 注册表

TOOLS: dict[str, ToolSpec] = {
    "kb_search": ToolSpec(
        name="kb_search",
        description=(
            "检索店铺政策、平台规则、商品资料与常见问题。"
            "正例：用户问『7天无理由怎么算』『这双鞋什么材质』时调用。"
            "反例：用户问『我的订单到哪了』时不要调用，应改用 get_logistics。"
        ),
        args_model=schemas.KBSearchArgs,
        func=_kb_search,
    ),
    "get_order": ToolSpec(
        name="get_order",
        description=(
            "按订单号 + 手机尾号查订单详情，必须两个参数齐全。"
            "正例：用户提供完整订单号与后四位时。"
            "反例：用户只有手机号没有订单号时不要调用，先追问订单号。"
        ),
        args_model=schemas.GetOrderArgs,
        func=_get_order,
    ),
    "get_logistics": ToolSpec(
        name="get_logistics",
        description=(
            "查运单号与承运商。正例：用户问『发到哪了』且已有订单号。"
            "反例：订单还没发货时不要调用。"
        ),
        args_model=schemas.GetLogisticsArgs,
        func=_get_logistics,
    ),
    "check_return_eligibility": ToolSpec(
        name="check_return_eligibility",
        description=(
            "判定某订单是否在退换窗口内，并给出运费承担方。"
            "正例：用户说『签收3天开胶了能退吗，运费谁出』。"
            "反例：用户只是问政策条款（『几天内可以退』）时不要调用，应改用 kb_search。"
        ),
        args_model=schemas.CheckReturnEligibilityArgs,
        func=_check_return_eligibility,
    ),
    "get_invoice_info": ToolSpec(
        name="get_invoice_info",
        description=(
            "按 SKU 查该商品能否开增值税专用发票、税率几个点。"
            "正例：用户说『SKU-A001 能开专票吗』『这个能开 17 个点吗』且已知商品。"
            "反例：用户只问开票流程（『专票要哪些证件』）时不要调用，应改用 kb_search。"
        ),
        args_model=schemas.GetInvoiceInfoArgs,
        func=_get_invoice_info,
    ),
    "create_ticket": ToolSpec(        name="create_ticket",
        description=(
            "登记售后工单，用于需要跟进但不必立即转人工的场景。"
            "正例：用户要求补发配件、登记回访。"
            "反例：用户已经在投诉时不要用本工具，应改用 handoff_to_human。"
        ),
        args_model=schemas.CreateTicketArgs,
        func=_create_ticket,
    ),
    "handoff_to_human": ToolSpec(
        name="handoff_to_human",
        description=(
            "转人工并生成工单摘要。"
            "正例：涉及赔付金额、已发货改地址、投诉、安全事件。"
            "反例：普通政策咨询不要调用，避免无效转人工拉高成本。"
        ),
        args_model=schemas.HandoffArgs,
        func=_handoff_to_human,
    ),
}


def call_tool(name: str, payload: dict[str, Any], timeout: int | None = None) -> dict:
    """统一入口：校验 → 超时控制 → 结构化返回。永不抛异常给上层。"""
    spec = TOOLS.get(name)
    if not spec:
        return {"ok": False, "error": "unknown_tool", "tool": name}

    try:
        args = spec.args_model(**payload)
    except ValidationError as exc:
        return {
            "ok": False,
            "error": "invalid_args",
            "tool": name,
            "detail": [{"field": e["loc"], "msg": e["msg"]} for e in exc.errors()],
        }

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(spec.func, args)
        try:
            result = future.result(timeout=timeout or config.TOOL_TIMEOUT_SECONDS)
        except FutureTimeout:
            return {"ok": False, "error": "timeout", "tool": name}
        except Exception as exc:  # noqa: BLE001 - 工具层兜底，不让异常穿透到图
            return {"ok": False, "error": "exception", "tool": name, "detail": str(exc)}

    return {"ok": True, "tool": name, "result": result}


def tool_schemas() -> list[dict]:
    """给 LLM function calling 用的 JSON Schema（第 3 周接模型时使用）。"""
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.args_model.model_json_schema(),
            },
        }
        for spec in TOOLS.values()
    ]
