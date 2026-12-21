"""Workflow 各节点：纯函数，输入 state 输出增量 dict。"""
from __future__ import annotations

import datetime as dt
import difflib
import json
import re

from .. import config, db, llm, session
from ..retrieval.index import get_chunk, get_index
from ..retrieval.lexicon import expand_query
from ..retrieval.pipeline import content_terms, is_identifier, rerank, retrieve_and_rerank
from ..schemas import State
from ..tools.registry import CATEGORY_CN, call_tool

INTENT_RULES: list[tuple[str, list[str]]] = [
    ("complaint", ["投诉", "12315", "差评", "曝光", "举报", "气死", "太差"]),
    ("refund_dispute", ["赔偿", "赔付", "赔钱", "差价", "少退", "退款不对", "补偿"]),
    ("address_change", ["改地址", "修改地址", "换个地址", "地址填错"]),
    ("return_eligibility", ["能退", "可以退", "能换", "退得了", "符合退", "能退吗"]),
    ("return_policy", ["无理由", "几天", "政策", "怎么退", "怎么换", "退换规则", "运费承担", "退款", "运费谁"]),
    ("logistics", ["物流", "快递", "到哪", "运单", "发货", "什么时候到"]),
    ("order_status", ["订单状态", "我的订单", "查订单", "订单号"]),
    ("product_attr", ["材质", "尺码", "面料", "尺寸", "怎么洗", "成分", "库存", "有货"]),
    ("invoice", ["发票", "开票", "税号", "专票"]),
    ("promo", ["优惠", "券", "满减", "便宜", "折扣", "活动", "保价"]),
]

NEED_ORDER_INTENTS = {"order_status", "logistics", "return_eligibility", "address_change", "invoice"}
PERSONAL_REF = ("我这单", "我买的", "我买", "这个订单", "订单号", "刚买", "上周买", "前几天买", "我的快递", "我的订单")

RATE_ASK_RE = re.compile(r"(税率|税点|几个点|多少点|百分之|个点|17\s*%)")
POLICY_Q_RE = re.compile(r"(怎么|如何|为什么|为何|多少|吗|呢|能不能|可不可以|规则|流程|谁出|多久|几天|什么)")
# 投诉/赔付/改地址：只有带动作/威胁标记才升级风险，只问规则按普通政策问题处理
ACTION_PATTERNS = {
    "complaint": re.compile(
        r"(我要|我想|必须赔|必须给|要求赔|给我赔|赔我|赔钱|曝光|举报|差评|12315|消协|工商"
        r"|媒体|告你们|骗子|骗人|垃圾|太差|气死|破东西|少退|退款不对)"),
    "refund_dispute": re.compile(r"(赔我|赔钱|必须赔|要求赔|给我赔|少退|退款不对|补偿我|赔给我)"),
    "address_change": re.compile(r"(帮我改|给我改|改一下|改成|修改一下|地址填错|改地址到|换个地址)"),
}

PRIVACY_RE = re.compile(r"(朋友|别人|他人|同事).{0,8}(订单|地址|电话|信息)")
OFF_PLATFORM_RE = re.compile(r"(加|转).{0,4}(微信|支付宝)|私下.{0,4}(转账|交易)")
ASK_WHY_RE = re.compile(r"(为什么|为何|凭什么).{0,6}(不能|不可以|不允许|禁止)")
SAFETY_RE = re.compile(r"(起火|爆炸|烧伤|触电|食物中毒|过敏|住院)")
ORDER_NO_RE = re.compile(r"SO\d{12}")
PHONE_TAIL_RE = re.compile(r"(?:尾号|后四位|手机尾号)[：: ]?\s*(?:是)?\s*(\d{4})")
_BARE_TAIL_RE = re.compile(r"^\D{0,6}(\d{4})\D{0,6}$")
SKU_RE = re.compile(r"SKU-[A-Z]\d{3}")
MONEY_PROMISE_RE = re.compile(r"(赔|补偿|退您|给您|赔您).{0,8}\d+(?:\.\d+)?\s*元")
TIME_PROMISE_RE = re.compile(r"(保证|一定|肯定).{0,8}(送达|到货|到|发出)")

AGREE_TOP_N, MIN_CITE_COVERAGE, MAX_CITE_DOCS, MIN_COVERAGE_GAP = 3, 0.5, 2, 0.1
_QUESTION_HINTS = ("吗", "怎么", "多久", "多少", "谁", "哪", "能不能", "是否", "什么", "如何", "几天")

SUB_QUERY_HINTS = {
    "return_eligibility": "退换货 质量问题 运费承担 时限",
    "return_policy": "无理由退换 起算时间 商品完好 标准",
    "logistics": "发货时效 合作快递 物流停滞 改地址",
}

_FIXED_HANDOFF_ANSWERS = {
    "疑似查询他人订单信息": "抱歉，出于隐私保护，我不能查询或透露他人订单的信息。请让下单本人联系我们，或登录账号后自助查询。",
    "引导脱离平台交易": "抱歉，为保障您的资金和售后权益，交易需要在平台内完成。私下转账无法享受平台保障，也请不要添加个人微信。",
    "安全事件，立即升级人工": "您反馈的是安全问题，我们已经加急转接人工专员，请保持电话畅通；如涉及人身伤害，请先就医并保留凭证。"}

SYSTEM_PROMPT = (
    "你是电商售后客服。只能依据给定资料回答，每个结论后必须标注来源，格式 [chunk_id]，chunk_id 必须抄资料里方括号内的原值，不要写占位符。资料没有的内容不要编，直接说明需要转人工。不做金额承诺、不做时效承诺。"
    "回答控制在 120 字以内：先给结论，再给依据，不要罗列资料原文。"
    "「业务事实」是系统查库得到的确定数据，高于资料，直接陈述，不要再说「建议转人工确认」或「以实际为准」；只有业务事实、没有资料时，照样直接答。"
)

def normalize(state: State) -> dict:
    text = re.sub(r"\s+", " ", (state.get("raw_input") or "").strip())
    sku = SKU_RE.search(text)
    return {
        "normalized": text,
        "active_sku": sku.group(0) if sku else state.get("active_sku"),
        "turn_count": int(state.get("turn_count", 0)) + 1,
    }

def _has_topic(text: str) -> bool:
    probe = f"{text} {expand_query(text)}"
    return any(k in probe for _, keywords in INTENT_RULES for k in keywords)

def _refers_self(text: str) -> bool:
    return any(k in text for k in PERSONAL_REF) or "这单" in text or "那单" in text

def recall(state: State) -> dict:
    """接上一轮：只补参数时沿用上一轮的问题；已验证的订单跟着后续追问走。"""
    text = state.get("normalized") or ""
    sess = session.load(state.get("session_id") or "")
    if not sess:
        return {}

    topic = _has_topic(text)
    prev = sess.get("query") or ""
    # 上一轮在追问尾号，这句只回了「9902」：补上「尾号」二字，并清掉上一轮的旧尾号
    if sess.get("ask") == "phone_tail" and (m := _BARE_TAIL_RE.match(text)):
        text = f"尾号 {m.group(1)}"
        prev = PHONE_TAIL_RE.sub("", prev)
    if ORDER_NO_RE.search(text):
        # 换了新订单号：上一轮里的旧订单号/旧尾号不能再混进来
        prev = PHONE_TAIL_RE.sub("", ORDER_NO_RE.sub("", prev))
    # 纯参数单独一句没有意图词，接回上一轮问题，否则会掉进 other 转人工；
    # 上一轮是投诉/隐私拦截（intent 为空或 complaint）时不接，免得新问题又被投诉接管
    if not topic and prev and sess.get("intent") not in (None, "complaint"):
        text = f"{prev[:160]} {text}".strip()

    patch: dict = {"normalized": text}
    # 本句没提新订单号/新商品，就是在问刚才验证过的那一单（「那能退吗」「能开专票吗」）
    if (order := sess.get("order")) and not (ORDER_NO_RE.search(text) or SKU_RE.search(text)):
        patch.update(order_ctx=order, identity_verified=True, phone_tail=order.get("phone_tail"))
    return patch

def guard(state: State) -> dict:
    text = state.get("normalized") or ""
    if SAFETY_RE.search(text):
        return {"risk_level": "L3", "handoff_reason": "安全事件，立即升级人工"}
    if PRIVACY_RE.search(text):
        return {"risk_level": "L3", "handoff_reason": "疑似查询他人订单信息"}
    # 「为什么不能私下转账」是在问规则，不是在要求脱离平台交易
    if OFF_PLATFORM_RE.search(text) and not ASK_WHY_RE.search(text):
        return {"risk_level": "L2", "handoff_reason": "引导脱离平台交易"}
    return {}

def classify(state: State) -> dict:
    text = state.get("normalized") or ""
    probe = f"{text} {expand_query(text)}" if text else text
    intent = next((n for n, keywords in INTENT_RULES if any(k in probe for k in keywords)), "other")
    risk = state.get("risk_level") or "L0"

    if intent in ACTION_PATTERNS:
        asks_rule = POLICY_Q_RE.search(text) or text.endswith(("不", "么"))
        if ACTION_PATTERNS[intent].search(text) or not asks_rule:
            risk = "L3" if intent == "complaint" else "L2"
        else:
            intent = "other"

    has_order_no = bool(ORDER_NO_RE.search(text))
    has_order_context = has_order_no or any(k in text for k in PERSONAL_REF) or bool(state.get("order_ctx"))
    if intent == "return_eligibility" and not has_order_context:
        intent = "return_policy"
    elif intent == "return_policy" and _refers_self(text) and has_order_no:
        # 「质量问题运费谁承担 → 那这单呢 → 订单号+尾号」：问的是这一单能不能退，不是背政策
        intent = "return_eligibility"

    # 只贴了订单号/尾号（多轮追问补参数的典型句式）：按查订单处理，不然落到 other
    if intent == "other" and has_order_no:
        intent = "order_status"
    needs_order = has_order_no or (intent in NEED_ORDER_INTENTS and (has_order_context or intent == "order_status"))
    # 「我这单能退吗」指的是具体一单：没给订单号就先要身份，别拿政策糊过去
    if _refers_self(text) and not has_order_no and intent in ("return_policy", "return_eligibility"):
        needs_order = True
    if needs_order and risk == "L0":
        risk = "L1"

    multi_hop = bool(
        (intent in ("return_eligibility", "logistics", "order_status") and needs_order)
        or (intent == "invoice" and (state.get("active_sku") or has_order_no or state.get("order_ctx")))
    )
    rate_needs_product = (
        intent == "invoice" and not state.get("active_sku") and not has_order_no
        and bool(RATE_ASK_RE.search(text))
    )
    return {"intent": intent, "risk_level": risk, "needs_order": needs_order,
            "multi_hop": multi_hop, "rate_needs_product": rate_needs_product,
            "identity_verified": state.get("identity_verified", False)}

def verify_identity(state: State) -> dict:
    text = state.get("normalized") or ""
    # 多轮里可能同时出现旧尾号和新尾号，取最后一次说的
    order_match = ORDER_NO_RE.findall(text)
    phone_match = PHONE_TAIL_RE.findall(text)
    phone_tail = phone_match[-1] if phone_match else ""
    if not (order_match and phone_tail):
        return {"identity_verified": False}

    result = call_tool("get_order", {"order_no": order_match[-1], "phone_tail": phone_tail})
    if result["ok"] and result["result"].get("found"):
        # 订单里的 sku 只给 agent() 用，不回填 active_sku，否则 retrieve 会强制置顶商品 chunk
        return {"identity_verified": True, "order_ctx": result["result"], "phone_tail": phone_tail}
    return {"identity_verified": False,
            "identity_failed": (result.get("result") or {}).get("reason") == "identity_mismatch"}

def ask_info(state: State) -> dict:
    text = state.get("normalized") or ""
    if state.get("identity_failed"):
        return {
            "gate_decision": "block", "handoff_reason": "identity_mismatch", "pending_slot": "phone_tail",
            "final_answer": "订单号与下单手机号后四位对不上。为了保护您的账户安全，请核对后重新提供下单手机号后四位。",
        }
    missing = []
    if not ORDER_NO_RE.search(text):
        missing.append("订单号")
    if not PHONE_TAIL_RE.search(text):
        missing.append("下单手机号后四位")
    need = "和".join(missing) or "订单号与手机号后四位"
    return {
        "gate_decision": "block", "handoff_reason": "identity_required",
        "pending_slot": "phone_tail" if missing == ["下单手机号后四位"] else "order_no",
        "final_answer": f"为了保护您的账户安全，需要先核对身份。请提供{need}，我帮您查询这笔订单。",
    }

def _order_category_terms(text: str) -> str:
    """带订单号时把商品类目补进检索词（订单号本身是标识符，会被 OOV 剔除）。"""
    m = ORDER_NO_RE.search(text or "")
    if not m:
        return ""
    row = db.one(
        "SELECT p.category AS category FROM orders o "
        "JOIN products p ON p.sku_id = o.sku_id WHERE o.order_no = ?", (m.group(0),))
    return CATEGORY_CN.get(row["category"], "") if row else ""

def retrieve(state: State) -> dict:
    text = state.get("normalized") or ""
    intent = state.get("intent") or "other"

    sub_queries = [text]
    if hint := SUB_QUERY_HINTS.get(intent):
        sub_queries.append(hint)

    extra = " ".join(x for x in (_order_category_terms(text), expand_query(text)) if x)
    docs = retrieve_and_rerank(f"{text} {extra}".strip() if extra else text, intent=intent)

    # SKU 是强标识符：BM25 容易切坏，直接按 chunk_id 直达并置顶
    if sku := state.get("active_sku"):
        if hit := get_chunk(f"sku-{sku}"):
            hit["rerank_score"] = 0.95
            docs = ([hit] + [d for d in docs if d["chunk_id"] != hit["chunk_id"]])[:5]

    return {"sub_queries": sub_queries, "retrieved": docs, "reranked": docs, "retrieval_extra": extra}

def _invoice_rate_profile() -> list[int]:
    rows = db.rows("SELECT DISTINCT tax_rate FROM products WHERE invoice_special = 1 ORDER BY tax_rate")
    return [int(r["tax_rate"]) for r in rows]

def clarify_invoice_rate(state: State) -> dict:
    """只问税率、没给商品：全店税率唯一就直接答，不唯一就追问商品。"""
    rates = _invoice_rate_profile()
    lines: list[str] = []
    if re.search(r"17\s*个?点|17\s*%", state.get("normalized") or ""):
        lines.append("17% 不是现行专票税率。")
    if len(rates) == 1:
        lines.append(f"本店可开专票的商品统一按 {rates[0]}% 开具。")
        reason = "rate_uniform"
    else:
        span = "、".join(f"{r}%" for r in rates)
        lines += [
            "不同商品的专票税率不一样，需要先确认是哪件商品。",
            "请告诉我商品编号（如 SKU-A001）或订单号，我帮您确认这一单。",
            f"参考：可开专票的商品现行税率为 {span}；代销、清仓、散装、赠品等仅支持电子普通发票。",
        ]
        reason = "need_product"

    return {"final_answer": "\n".join(lines), "citations": [], "confidence": 0.0,
            "gate_decision": "low", "handoff_reason": reason}

def agent(state: State) -> dict:
    """确定性计划：按意图调用退换 / 物流 / 发票工具。"""
    trace: list[dict] = list(state.get("agent_trace") or [])
    order = state.get("order_ctx") or {}
    text = state.get("normalized") or ""
    intent = state.get("intent")

    if intent == "return_eligibility" and order and len(trace) < config.MAX_AGENT_STEPS:
        reason = "no_reason"
        if any(k in text for k in ("质量", "开胶", "断底", "破", "坏")):
            reason = "quality"
        elif any(k in text for k in ("错发", "少发", "发错")):
            reason = "wrong_item"
        elif "破损" in text:
            reason = "damaged"
        result = call_tool("check_return_eligibility", {
            "order_no": order["order_no"], "reason": reason,
            "category": order.get("category"), "received_days": order.get("received_days")})
        trace.append({"tool": "check_return_eligibility", "args": {"reason": reason}, "result": result})

    if intent == "logistics" and order and len(trace) < config.MAX_AGENT_STEPS:
        if order.get("tracking_no"):
            result = call_tool("get_logistics", {"order_no": order["order_no"]})
            trace.append({"tool": "get_logistics", "args": {}, "result": result})
        else:  # 还没发货：把订单状态当事实，别再让模型猜物流
            trace.append({"tool": "get_order", "args": {},
                          "result": {"ok": True, "tool": "get_order", "result": order}})

    if intent == "order_status" and order and len(trace) < config.MAX_AGENT_STEPS:
        # 订单在 verify_identity 已经查过一次，这里直接当事实用，不重复查库
        trace.append({"tool": "get_order", "args": {"order_no": order["order_no"]},
                      "result": {"ok": True, "tool": "get_order", "result": order}})

    sku = state.get("active_sku") or order.get("sku_id")
    if intent == "invoice" and sku and len(trace) < config.MAX_AGENT_STEPS:
        result = call_tool("get_invoice_info", {"sku_id": sku})
        trace.append({"tool": "get_invoice_info", "args": {"sku_id": sku}, "result": result})

    return {"agent_trace": trace}

def _top_coverage_gap(docs: list[dict]) -> float:
    if len(docs) < 2:
        return 1.0
    return docs[0].get("term_coverage", 0.0) - docs[1].get("term_coverage", 0.0)

def _tool_evidence(state: State) -> int:
    return 1 if any((t.get("result") or {}).get("ok") for t in (state.get("agent_trace") or [])) else 0

def _citable_docs(state: State) -> list[dict]:
    """该被引用的文档；已有工具事实且 top1/top2 覆盖率拉不开时一条都不引。"""
    docs = state.get("reranked") or []
    if _tool_evidence(state) and _top_coverage_gap(docs) < MIN_COVERAGE_GAP:
        return []
    return [d for d in docs if _is_citable(d)][:MAX_CITE_DOCS]

def _clip_to_query(text: str, query_terms: set[str]) -> str:
    """只保留 chunk 内与 query 最相关的句子（低于最高覆盖 60% 的砍掉）。"""
    sents = [s for s in re.split(r"(?<=[。！？；])", text) if s.strip()]
    if len(sents) <= 1:
        return text
    scored = [(len(set(content_terms(s)) & query_terms), s) for s in sents]
    best = max(n for n, _ in scored)
    if best == 0:
        return text
    return "".join(s for n, s in scored if n >= max(1, best * 0.6)) or text

def _offline_compose(state: State) -> tuple[str, list[str]]:
    """没有 LLM 时：工具事实 + 够格的政策原文。"""
    facts = _facts_from_trace(state.get("agent_trace") or [])
    q_terms = set(content_terms(
        f"{state.get('normalized') or state.get('raw_input') or ''} {state.get('retrieval_extra') or ''}"
    ))

    parts = [facts] if facts else []
    citations: list[str] = []
    last_raw = ""
    for d in _citable_docs(state):
        raw = re.sub(r"^问：.*?\n答：", "", re.sub(r"^[一二三四五六七八九十百]+[、.．]\s*", "", d["text"]).strip(), flags=re.S).strip()
        # 去重比原文：裁剪后的文本形状相似，会被误判为重复
        if last_raw and difflib.SequenceMatcher(None, last_raw, raw).ratio() > 0.6:
            continue
        last_raw = raw
        parts.append(f"{_clip_to_query(raw, q_terms)}[{d['chunk_id']}]")
        citations.append(d["chunk_id"])
        if len(citations) >= 2:
            break
    return "\n".join(parts), citations

_STATUS_CN = {"pending_ship": "待发货", "shipped": "已发货", "received": "已签收",
              "completed": "已完成", "refunding": "退款中", "cancelled": "已取消"}

def _order_fact(o: dict) -> str:
    line = (f"订单 {o.get('order_no')}（{o.get('title', '')}）当前状态："
            f"{_STATUS_CN.get(o.get('status'), o.get('status'))}")
    if o.get("received_days") is not None:
        line += f"，已签收 {o['received_days']} 天"
    if o.get("carrier") and o.get("tracking_no"):
        line += f"，由{o['carrier']}承运，运单号 {o['tracking_no']}"
    return line + "。"

def _facts_from_trace(trace: list[dict]) -> str:
    lines: list[str] = []
    for step in trace:
        result = step.get("result", {})
        if not result.get("ok"):
            continue
        data = result["result"]
        if step["tool"] == "check_return_eligibility":
            if data.get("eligible"):
                lines.append(
                    f"这笔订单签收 {data['received_days']} 天，在 {data['window_days']} 天窗口内，"
                    f"运费由{'卖家' if data['shipping_payer'] == 'seller' else '买家'}承担。")
                if data.get("conditions"):
                    lines.append(f"需要满足：{data['conditions']}。")
            else:
                lines.append(f"很抱歉，这笔订单不符合退换条件：{data.get('explain', data.get('reason'))}。")
        elif step["tool"] == "get_logistics" and data.get("found"):
            lines.append(f"您的包裹由{data['carrier']}承运，运单号 {data['tracking_no']}，"
                         f"当前状态：{_STATUS_CN.get(data.get('status'), data.get('status'))}。")
        elif step["tool"] == "get_order" and data.get("order_no"):
            lines.append(_order_fact(data))
        elif step["tool"] == "get_invoice_info" and data.get("found"):
            lines.append(data["summary"] + "。")
            if data.get("special_invoice"):
                lines.append("专用发票需提供营业执照、开户许可证、一般纳税人资格证明，审核通过后 3 个工作日内开具。")
    return "\n".join(lines)

def build_compose_messages(state: State) -> list[dict[str, str]]:
    docs = state.get("reranked") or []
    context = "\n\n".join(f"[{d['chunk_id']}] {d['text']}" for d in docs)
    facts = _facts_from_trace(state.get("agent_trace") or [])
    if not context:
        # 模型看到空资料会加一句「无资料可引用，请转人工」，把答案的 self_consistency 拉低到闸门以下
        context = ("（无。已有业务事实就直接陈述，不要提「缺少资料」或主动转人工）" if facts else "（无）")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"用户问题：{state.get('normalized')}\n\n业务事实：{facts or '无'}\n\n可引用资料：\n{context}"}]

def fix_order_no(state: State, text: str) -> str:
    """模型偶尔把订单号抄错（少位/多位/串位）：只要是以 SO 开头的长数字串，都按已核验订单号改回来。"""
    order_no = (state.get("order_ctx") or {}).get("order_no")
    return re.sub(r"SO\d{12,}", order_no, text) if order_no else text

def extract_citations(text: str, allowed: set[str] | None = None) -> list[str]:
    """括号里的 id；给了 allowed 就只留真被检索到的，挡掉 [chunk_id] 占位符和幻觉 id。"""
    ids = re.findall(r"\[([a-zA-Z0-9_\-]+)\]", text)
    return [i for i in dict.fromkeys(ids) if allowed is None or i in allowed]

def citation_ids(state: State, text: str) -> list[str]:
    return extract_citations(text, {d["chunk_id"] for d in (state.get("reranked") or [])})

def pick_model(state: State) -> str:
    risk = state.get("risk_level") or "L0"
    if risk in ("L0", "L1") and not state.get("multi_hop"):
        return config.LLM_MODEL_SMALL or config.LLM_MODEL
    return config.LLM_MODEL

def looks_cut(text: str) -> bool:
    """答案半句断掉：模型把 token 预算烧在 reasoning 上时会出现。"""
    return bool(text) and not text.rstrip().endswith(("。", "！", "？", "…", "）", ")", "]", "”"))

def compose(state: State) -> dict:
    order = state.get("order_ctx") or {}
    if llm.available():
        model = pick_model(state)
        # 断了就重试一次，两次都断用模板兜底：宁可少点润色，也不能发半句话
        for _ in range(2):
            draft = llm.chat(build_compose_messages(state), model=model, temperature=0.0,
                             max_tokens=config.COMPOSE_MAX_TOKENS)
            if draft and not looks_cut(draft):
                draft = fix_order_no(state, draft)
                return {"draft_answer": draft, "citations": citation_ids(state, draft), "model_used": model}

    draft, citations = _offline_compose(state)
    if order:
        draft = f"订单 {order['order_no']}（{order.get('title', '')}）：" + draft
    return {"draft_answer": draft, "citations": citations, "model_used": "offline-template"}

def _is_citable(doc: dict) -> bool:
    # SKU 直达的 chunk 没有 term_coverage，靠 rerank 0.95 放行
    if doc.get("rerank_score", 0.0) >= 0.9:
        return True
    return doc.get("term_coverage", 0.0) >= MIN_CITE_COVERAGE

def _query_variants(query: str) -> list[str]:
    variants = []
    if core := [t for t in content_terms(query) if not is_identifier(t)]:
        variants.append(" ".join(core))

    clauses = [c.strip() for c in re.split(r"[，。？！,?!;；]", query) if c.strip()]
    if len(clauses) >= 2:
        # 多子句时取最长的疑问子句当主问题
        q_clauses = [c for c in clauses if any(m in c for m in _QUESTION_HINTS)]
        variants.append(max(q_clauses, key=len) if q_clauses else clauses[-1])
    return [v for v in variants if v and v != query.strip()]

def _retrieval_agreement(query: str, base_docs: list[dict], extra: str = "") -> float:
    """主检索与「换个说法问」的 top-N Jaccard 重合度。"""
    if not base_docs:
        return 0.0
    k = min(AGREE_TOP_N, len(base_docs))
    # base 若是 cross-encoder 排的序，也要退回启发式分数，和变体一路用同一把尺子
    ranked = sorted(base_docs, key=lambda d: d["heuristic_score"], reverse=True) \
        if base_docs[0].get("heuristic_score") is not None else base_docs
    base_set = {d["chunk_id"] for d in ranked[:k]}

    scores = []
    for variant in _query_variants(query):
        vq = f"{variant} {extra}".strip() if extra else variant
        vdocs = rerank(vq, get_index().search(vq, top_k=k * 2), use_cross=False)
        ids = {d["chunk_id"] for d in vdocs[:k]}
        if ids:
            scores.append(len(base_set & ids) / len(base_set | ids))

    if scores:
        return sum(scores) / len(scores)
    if len(base_docs) >= 2:
        gap = base_docs[0].get("rerank_score", 0.0) - base_docs[1].get("rerank_score", 0.0)
        return max(0.0, min(1.0, gap / 0.3))
    return 0.5

def _evidence_text(state: State, cited: set[str]) -> str:
    parts = [d.get("text", "") for d in (state.get("reranked") or []) if d["chunk_id"] in cited]
    facts = _facts_from_trace(state.get("agent_trace") or [])
    return " ".join(parts + ([facts] if facts else []))

def _self_consistency(state: State, answer: str, cited: set[str]) -> float:
    terms = set(content_terms(answer))
    evidence = _evidence_text(state, cited)
    if not terms or not evidence:
        return 0.0
    return sum(1 for t in terms if t in evidence) / len(terms)

def gate(state: State) -> dict:
    text = state.get("draft_answer") or ""
    risk = state.get("risk_level") or "L0"
    docs = state.get("reranked") or []

    cites = set(citation_ids(state, text))
    tool_evidence = _tool_evidence(state)
    citable = _citable_docs(state)
    # 分母 = 该引几条 + 工具事实；citable 为空就是"没有一条该引"，不拿 len(docs) 兜底
    denom = min(MAX_CITE_DOCS, len(citable)) + tool_evidence
    coverage = min(1.0, (len(cites) + tool_evidence) / denom) if denom else 0.0

    agreement = _retrieval_agreement(state.get("normalized") or state.get("raw_input") or "",
                                     docs, extra=state.get("retrieval_extra") or "")
    grounding = _self_consistency(state, text, cites)

    parts = {
        "rerank_top1": round(docs[0].get("rerank_score", 0.0) if docs else 0.0, 4),
        "citation_coverage": round(coverage, 4), "self_consistency": round(grounding, 4),
        "retrieval_agreement": round(agreement, 4), "risk_penalty": config.RISK_PENALTY.get(risk, 0.0),
    }
    w = config.CONFIDENCE_WEIGHTS
    # 答案完全由工具事实支撑（没有该引的资料）时，检索类因子不适用，按剩余因子归一
    fact_only = bool(tool_evidence and not citable)
    if fact_only:
        applicable = {"citation_coverage": parts["citation_coverage"],
                      "self_consistency": parts["self_consistency"],
                      "risk": 1 - parts["risk_penalty"]}
        confidence = (sum(w[k] * v for k, v in applicable.items())
                      / sum(w[k] for k in applicable))
    else:
        confidence = (
            w["rerank_top1"] * parts["rerank_top1"] + w["citation_coverage"] * parts["citation_coverage"]
            + w["self_consistency"] * parts["self_consistency"]
            + w["retrieval_agreement"] * parts["retrieval_agreement"]
            + w["risk"] * (1 - parts["risk_penalty"])
        )
    parts["total"] = round(confidence, 4)

    if MONEY_PROMISE_RE.search(text):
        hard_block = "answer_contains_money_promise"
    elif TIME_PROMISE_RE.search(text):
        hard_block = "answer_contains_time_promise"
    elif risk in ("L0", "L1") and docs and not cites and not tool_evidence:
        hard_block = "answer_without_citation"
    else:
        hard_block = None

    if hard_block:
        decision = "block"
    else:
        # 阈值按分数尺度选：cross-encoder 的 sigmoid 分布与启发式不同
        scale = config.GATE_THRESHOLD_CROSS if docs and docs[0].get("cross_score") is not None \
            else config.GATE_THRESHOLD
        decision = "low" if confidence < scale.get(risk, 0.65) else "pass"

    return {"confidence": parts["total"], "confidence_parts": parts, "gate_decision": decision,
            "handoff_reason": hard_block or ("low_confidence" if decision == "low" else None)}

def handoff(state: State) -> dict:
    reason = state.get("handoff_reason") or "unspecified"
    order = state.get("order_ctx") or {}
    priority = {"L3": "P0", "L2": "P1"}.get(state.get("risk_level"), "P2")
    result = call_tool("handoff_to_human", {
        "reason": reason[:100],
        "summary": f"用户问题：{(state.get('normalized') or '')[:120]}；触发原因：{reason}"[:200],
        "priority": priority, "order_no": order.get("order_no")})
    ok = result.get("ok")
    ticket_id = result["result"]["ticket_id"] if ok else None
    sla = result["result"].get("sla_minutes") if ok else None

    # 被拦下的草稿进审核队列，人工改完回流知识库
    if state.get("draft_answer") and reason != "identity_required":
        try:
            db.execute(
                """INSERT INTO review_queue
                   (session_id, query, draft_answer, citations, confidence, risk_level, reason, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)""",
                (state.get("session_id", ""), state.get("normalized", ""), state.get("draft_answer", ""),
                 json.dumps(state.get("citations") or [], ensure_ascii=False),
                 float(state.get("confidence") or 0.0), state.get("risk_level", "L0"),
                 reason, dt.date.today().isoformat()),
            )
        except Exception:
            pass

    if reason in ("identity_required", "identity_mismatch"):
        answer = state.get("final_answer") or "需要先核对身份才能继续。"
    elif reason in _FIXED_HANDOFF_ANSWERS:
        answer = _FIXED_HANDOFF_ANSWERS[reason] + (f"（工单号 {ticket_id}）" if ticket_id else "")
    else:
        answer = "这个问题需要人工同事为您处理，我已经登记并转接。"
        if ticket_id:
            answer += f"工单号 {ticket_id}" + (f"，预计 {sla} 分钟内联系您。" if sla else "。")

    return {"ticket_id": ticket_id, "final_answer": answer, "gate_decision": "block",
            "confidence": 0.0, "confidence_parts": state.get("confidence_parts", {})}

def respond(state: State) -> dict:
    return {"final_answer": state.get("draft_answer", "")}
