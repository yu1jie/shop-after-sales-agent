"""工具层：Pydantic 校验入参、超时控制、只返回结构化事实且永不抛异常。"""
from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Callable, NamedTuple

from pydantic import BaseModel, ValidationError
from .. import config, db, schemas
from ..retrieval.pipeline import hybrid_search, rerank

CATEGORY_CN = {"food": "食品", "shoes": "鞋靴", "apparel": "服饰", "appliance": "小家电", "digital": "数码", "other": "其他"}

class ToolSpec(NamedTuple):
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable[[BaseModel], dict]

def _days_since(iso: str | None) -> int | None:
    return (dt.date.today() - dt.date.fromisoformat(iso)).days if iso else None

def _kb_search(args: schemas.KBSearchArgs) -> dict:
    docs = hybrid_search(args.query, top_k=max(args.top_k * 3, 10))
    if args.category:
        docs = [d for d in docs if d.get("doc_type") == args.category]
    docs = rerank(args.query, docs, top_k=args.top_k)
    return {"query": args.query, "count": len(docs), "hits": [
        {"chunk_id": d["chunk_id"], "doc_type": d.get("doc_type"), "title": d.get("title", ""),
         "text": d.get("text", ""), "score": d.get("rerank_score", 0.0)} for d in docs]}

def _get_order(args: schemas.GetOrderArgs) -> dict:
    if not (o := db.one("SELECT * FROM orders WHERE order_no = ?", (args.order_no,))):
        return {"found": False, "reason": "order_not_found"}
    if args.phone_tail is not None and o["buyer_phone_tail"] != args.phone_tail:
        return {"found": False, "reason": "identity_mismatch"}
    prod = db.one("SELECT * FROM products WHERE sku_id = ?", (o["sku_id"],))
    return {
        "found": True, "order_no": o["order_no"], "sku_id": o["sku_id"],
        "title": prod["title"] if prod else o["sku_id"], "category": prod["category"] if prod else "other",
        "qty": o["qty"], "amount_yuan": round(o["amount_cents"] / 100, 2), "status": o["status"],
        "paid_at": o["paid_at"], "shipped_at": o["shipped_at"], "received_at": o["received_at"],
        "carrier": o["carrier"], "tracking_no": o["tracking_no"], "received_days": _days_since(o["received_at"]),
    }

def _get_logistics(args: schemas.GetLogisticsArgs) -> dict:
    if not (o := db.one("SELECT order_no, status, carrier, tracking_no, shipped_at FROM orders WHERE order_no = ?", (args.order_no,))):
        return {"found": False, "reason": "order_not_found"}
    if not o["tracking_no"]:
        return {"found": False, "reason": "not_shipped", "status": o["status"]}
    return {"found": True, **o, "note": "物流轨迹需对接快递开放平台，初版仅返回运单信息"}

def _check_return_eligibility(args: schemas.CheckReturnEligibilityArgs) -> dict:
    if not (o := db.one("SELECT * FROM orders WHERE order_no = ?", (args.order_no,))):
        return {"eligible": False, "reason": "order_not_found"}
    cat = args.category or (db.one("SELECT category FROM products WHERE sku_id = ?", (o["sku_id"],)) or {}).get("category") or "other"
    days = args.received_days if args.received_days is not None else _days_since(o["received_at"])
    if days is None:
        return {"eligible": False, "reason": "not_received", "received_days": None}
    rules = db.rows("SELECT * FROM return_rules WHERE reason_type = ? AND (category = ? OR category = 'all')", (args.reason, cat))
    if not rules:
        return {"eligible": False, "reason": "no_matching_rule", "received_days": days}
    rule = min(rules, key=lambda r: r["category"] != cat)  # 具体类目优先于 all
    base = {"rule_id": rule["rule_id"], "received_days": days}
    if rule["window_days"] == 0:
        return {"eligible": False, "reason": "category_not_supported", **base, "explain": f"{CATEGORY_CN.get(cat, cat)}类商品不支持该退换类型"}
    if days > rule["window_days"]:
        return {"eligible": False, "reason": "out_of_window", **base, "window_days": rule["window_days"],
                "explain": f"已签收 {days} 天，超出 {rule['window_days']} 天窗口"}
    return {"eligible": True, **base, "window_days": rule["window_days"], "shipping_payer": rule["shipping_payer"],
            "conditions": rule["conditions"], "explain": f"签收 {days} 天，在 {rule['window_days']} 天窗口内，运费由 {rule['shipping_payer']} 承担"}

def _new_ticket(order_no, issue_type: str, summary: str, priority: str) -> str:
    today = dt.date.today()
    # BEGIN IMMEDIATE 原子生成单号，避免并发转人工同时 COUNT 撞主键（§55）
    with db.connect() as c:
        c.isolation_level = None
        c.execute("BEGIN IMMEDIATE")
        try:
            n = int(c.execute("SELECT COUNT(*) FROM tickets").fetchone()[0])
            tid = f"T{today:%Y%m%d}{n + 1:04d}"
            c.execute("INSERT INTO tickets (ticket_id, order_no, issue_type, summary, priority, status, created_at) VALUES (?, ?, ?, ?, ?, 'open', ?)",
                      (tid, order_no, issue_type, summary, priority, today.isoformat()))
            c.execute("COMMIT")
            return tid
        except Exception:
            c.execute("ROLLBACK")
            raise

def _create_ticket(args: schemas.CreateTicketArgs) -> dict:
    return {"ticket_id": _new_ticket(args.order_no, args.issue_type, args.summary, args.priority), "priority": args.priority, "status": "open"}

def _handoff_to_human(args: schemas.HandoffArgs) -> dict:
    return {"ticket_id": _new_ticket(args.order_no, "转人工", args.summary, args.priority), "priority": args.priority,
            "reason": args.reason, "sla_minutes": {"P0": 15, "P1": 60, "P2": 240}[args.priority]}

def _get_invoice_info(args: schemas.GetInvoiceInfoArgs) -> dict:
    row = db.one("SELECT sku_id, title, category, price_cents, invoice_special, tax_rate, invoice_note FROM products WHERE sku_id = ?", (args.sku_id,))
    if not row:
        return {"found": False, "reason": "sku_not_found", "sku_id": args.sku_id}
    special, note = bool(row["invoice_special"]), row["invoice_note"] or ""
    summary = (f"{row['title']}（{row['sku_id']}）可开增值税专用发票，税率 {row['tax_rate']}%" if special else
               f"{row['title']}（{row['sku_id']}）仅支持电子普通发票，不可开增值税专用发票" + (f"：{note}" if note else ""))
    return {"found": True, "sku_id": row["sku_id"], "title": row["title"], "category": row["category"],
            "price_yuan": round(row["price_cents"] / 100, 2), "special_invoice": special,
            "tax_rate": int(row["tax_rate"]) if special else 0, "reason": "" if special else note, "summary": summary}

_TOOL_DEFS = (
    ("kb_search", "检索店铺政策、平台规则、商品资料与常见问题。正例：用户问『7天无理由怎么算』『这双鞋什么材质』时调用。反例：用户问『我的订单到哪了』时不要调用，应改用 get_logistics。", schemas.KBSearchArgs, _kb_search),
    ("get_order", "按订单号查订单详情：客户发订单链接时可直接按单号查；纯文本手报单号时需配合手机后四位核验。反例：没有订单号时不要调用，先引导发送订单链接。", schemas.GetOrderArgs, _get_order),
    ("get_logistics", "查运单号与承运商。正例：用户问『发到哪了』且已有订单号。反例：订单还没发货时不要调用。", schemas.GetLogisticsArgs, _get_logistics),
    ("check_return_eligibility", "判定某订单是否在退换窗口内，并给出运费承担方。正例：用户说『签收3天开胶了能退吗，运费谁出』。反例：用户只是问政策条款（『几天内可以退』）时不要调用，应改用 kb_search。", schemas.CheckReturnEligibilityArgs, _check_return_eligibility),
    ("get_invoice_info", "按 SKU 查该商品能否开增值税专用发票、税率几个点。正例：用户说『SKU-A001 能开专票吗』『这个能开 17 个点吗』且已知商品。反例：用户只问开票流程（『专票要哪些证件』）时不要调用，应改用 kb_search。", schemas.GetInvoiceInfoArgs, _get_invoice_info),
    ("create_ticket", "登记售后工单，用于需要跟进但不必立即转人工的场景。正例：用户要求补发配件、登记回访。反例：用户已经在投诉时不要用本工具，应改用 handoff_to_human。", schemas.CreateTicketArgs, _create_ticket),
    ("handoff_to_human", "转人工并生成工单摘要。正例：涉及赔付金额、已发货改地址、投诉、安全事件。反例：普通政策咨询不要调用，避免无效转人工拉高成本。", schemas.HandoffArgs, _handoff_to_human),
)
TOOLS: dict[str, ToolSpec] = {n: ToolSpec(n, d, m, f) for n, d, m, f in _TOOL_DEFS}

def call_tool(name: str, payload: dict[str, Any], timeout: int | None = None) -> dict:
    if not (spec := TOOLS.get(name)):
        return {"ok": False, "error": "unknown_tool", "tool": name}
    try:
        args = spec.args_model(**payload)
    except ValidationError as exc:
        return {"ok": False, "error": "invalid_args", "tool": name, "detail": [{"field": e["loc"], "msg": e["msg"]} for e in exc.errors()]}
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            return {"ok": True, "tool": name, "result": pool.submit(spec.func, args).result(timeout=timeout or config.TOOL_TIMEOUT_SECONDS)}
        except FutureTimeout:
            return {"ok": False, "error": "timeout", "tool": name}
        except Exception as exc:
            return {"ok": False, "error": "exception", "tool": name, "detail": str(exc)}

def tool_schemas() -> list[dict]:
    return [{"type": "function", "function": {"name": s.name, "description": s.description, "parameters": s.args_model.model_json_schema()}} for s in TOOLS.values()]
