"""Workflow 各节点：纯函数，输入 state 输出增量 dict。"""
from __future__ import annotations

import datetime as dt, difflib, json, re

from .. import config, db, llm, session
from ..retrieval.index import get_chunk, get_index
from ..retrieval.lexicon import expand_query
from ..retrieval.pipeline import content_terms, is_identifier, rerank, retrieve_and_rerank
from ..schemas import State
from ..tools.registry import CATEGORY_CN, call_tool

INTENT_RULES: list[tuple[str, list[str]]] = [
    ("complaint", ["投诉", "12315", "差评", "曝光", "举报", "气死", "太差"]),
    ("refund_dispute", ["赔偿", "赔付", "赔钱", "赔我", "差价", "少退", "退款不对", "补偿"]),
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
# 投诉/赔付/改地址：有动作/威胁才升级风险，纯问规则按普通政策处理
ACTION_PATTERNS = {
    "complaint": re.compile(r"(我要|我想|必须赔|必须给|要求赔|给我赔|赔我|赔钱|曝光|举报|差评|12315|消协|工商|媒体|告你们|骗子|骗人|垃圾|太差|气死|破东西|少退|退款不对)"),
    "refund_dispute": re.compile(r"((?<!能)赔我|赔钱|必须赔|要求赔|给我赔|少退|退款不对|补偿我|赔给我)"),
    "address_change": re.compile(r"(帮我改|给我改|改一下|改成|修改一下|地址填错|改地址到|换个地址)"),
}
PRIVACY_RE, OFF_PLATFORM_RE = re.compile(r"(朋友|别人|他人|同事).{0,8}(订单|地址|电话|信息)"), re.compile(r"(加|转).{0,4}(微信|支付宝)|私下.{0,4}(转账|交易)")
ASK_WHY_RE, SAFETY_RE = re.compile(r"(为什么|为何|凭什么).{0,6}(不能|不可以|不允许|禁止)"), re.compile(r"(起火|爆炸|烧伤|触电|食物中毒|过敏|住院)")
ORDER_NO_RE, PHONE_TAIL_RE = re.compile(r"SO\d{12}"), re.compile(r"(?:尾号|后四位|手机尾号)[：: ]?\s*(?:是)?\s*(\d{4})")
# 客户发送的下单链接（路径或查询参数含 SO 订单号），清洗为标准「订单 SO...」以免 URL 词触发 OOV
ORDER_LINK_RE = re.compile(r"https?://[^\s\u4e00-\u9fff，。？！、；：\"'）)<>]*?(SO\d{12})[^\s\u4e00-\u9fff，。？！、；：\"'）)<>]*")
_BARE_TAIL_RE, SKU_RE = re.compile(r"^\D{0,6}(\d{4})\D{0,6}$"), re.compile(r"SKU-[A-Z]\d{3}")
MONEY_PROMISE_RE = re.compile(r"(赔|补偿|退您|给您|赔您).{0,8}\d+(?:\.\d+)?\s*元")
TIME_PROMISE_RE = re.compile(r"(保证|一定|肯定).{0,8}(送达|到货|到|发出)")

AGREE_TOP_N, MIN_CITE_COVERAGE, MAX_CITE_DOCS, MIN_COVERAGE_GAP = 3, 0.5, 2, 0.1
_QUESTION_HINTS = ("吗", "怎么", "多久", "多少", "谁", "哪", "能不能", "是否", "什么", "如何", "几天")
_RETURN_REASONS = (("quality", ("质量", "开胶", "断底", "破", "坏")), ("wrong_item", ("错发", "少发", "发错")), ("damaged", ("破损",)))
_FIXED_HANDOFF_ANSWERS = {
    "疑似查询他人订单信息": "抱歉，出于隐私保护，我不能查询或透露他人订单的信息。请让下单本人联系我们，或登录账号后自助查询。",
    "引导脱离平台交易": "抱歉，为保障您的资金和售后权益，交易需要在平台内完成。私下转账无法享受平台保障，也请不要添加个人微信。",
    "安全事件，立即升级人工": "您反馈的是安全问题，我们已经加急转接人工专员，请保持电话畅通；如涉及人身伤害，请先就医并保留凭证。",
}
_STATUS_CN = {"pending_ship": "待发货", "shipped": "已发货", "received": "已签收", "completed": "已完成", "refunding": "退款中", "cancelled": "已取消"}
SYSTEM_PROMPT = (
    "你是电商售后客服。只能依据给定资料回答，每个结论后必须标注来源，格式 [chunk_id]，chunk_id 必须抄资料里方括号内的原值，不要写占位符。资料没有的内容不要编，直接说明需要转人工。不做金额承诺、不做时效承诺。"
    "回答控制在 120 字以内：先给结论，再给依据，不要罗列资料原文。"
    "「业务事实」是系统查库得到的确定数据，高于资料，直接陈述，不要再说「建议转人工确认」或「以实际为准」；只有业务事实、没有资料时，照样直接答。"
)

_refers_self = lambda t: any(k in t for k in (*PERSONAL_REF, "这单", "那单"))
_tool_evidence = lambda s: int(any((t.get("result") or {}).get("ok") for t in (s.get("agent_trace") or [])))

def normalize(state: State) -> dict:
    text = re.sub(r"\s+", " ", (state.get("raw_input") or "").strip())
    from_link = bool(ORDER_LINK_RE.search(text))
    if from_link:
        text = re.sub(r"\s+", " ", ORDER_LINK_RE.sub(lambda m: f" 订单 {m.group(1)} ", text)).strip()
    sku = SKU_RE.search(text)
    return {"normalized": text, "active_sku": sku.group(0) if sku else state.get("active_sku"),
            "from_order_link": from_link}

def recall(state: State) -> dict:
    """接上一轮：纯参数沿用上一轮问题；已验证订单跟着后续追问走。"""
    text = state.get("normalized") or ""
    if not (sess := session.load(state.get("session_id") or "")):
        return {}
    probe = f"{text} {expand_query(text)}"
    topic, prev = any(k in probe for _, kws in INTENT_RULES for k in kws), sess.get("query") or ""
    if sess.get("ask") == "phone_tail" and (m := _BARE_TAIL_RE.match(text)):
        text, prev = f"尾号 {m.group(1)}", PHONE_TAIL_RE.sub("", prev)
    if ORDER_NO_RE.search(text):
        prev = PHONE_TAIL_RE.sub("", ORDER_NO_RE.sub("", prev))
    # 上一轮是投诉/拦截时不拼回，免得新消息被旧话题接管
    if not topic and prev and sess.get("intent") not in (None, "complaint"):
        text = f"{prev[:160]} {text}".strip()
    patch: dict = {"normalized": text}
    if (order := sess.get("order")) and not (ORDER_NO_RE.search(text) or SKU_RE.search(text)):
        patch.update(order_ctx=order, identity_verified=True)
    return patch

def guard(state: State) -> dict:
    text = state.get("normalized") or ""
    if SAFETY_RE.search(text):
        return {"risk_level": "L3", "handoff_reason": "安全事件，立即升级人工"}
    if PRIVACY_RE.search(text):
        return {"risk_level": "L3", "handoff_reason": "疑似查询他人订单信息"}
    if OFF_PLATFORM_RE.search(text) and not ASK_WHY_RE.search(text):
        return {"risk_level": "L2", "handoff_reason": "引导脱离平台交易"}
    return {}

def classify(state: State) -> dict:
    text = state.get("normalized") or ""
    probe = f"{text} {expand_query(text)}" if text else text
    intent = next((n for n, kws in INTENT_RULES if any(k in probe for k in kws)), "other")
    risk = state.get("risk_level") or "L0"
    if intent in ACTION_PATTERNS:
        if ACTION_PATTERNS[intent].search(text) or not (POLICY_Q_RE.search(text) or text.endswith(("不", "么"))):
            risk = "L3" if intent == "complaint" else "L2"
        else:
            intent = "other"
    has_no, order_ctx = bool(ORDER_NO_RE.search(text)), state.get("order_ctx")
    has_ctx = has_no or any(k in text for k in PERSONAL_REF) or bool(order_ctx)
    if intent == "return_eligibility" and not has_ctx:
        intent = "return_policy"
    elif intent == "return_policy" and _refers_self(text) and has_no:
        intent = "return_eligibility"
    elif intent == "other" and has_no:
        intent = "order_status"
    needs_order = has_no or (intent in NEED_ORDER_INTENTS and (has_ctx or intent == "order_status")) or (_refers_self(text) and intent in ("return_policy", "return_eligibility"))
    if needs_order and risk == "L0":
        risk = "L1"
    multi_hop = bool((intent in ("return_eligibility", "logistics", "order_status") and needs_order) or (intent == "invoice" and (state.get("active_sku") or has_no or order_ctx)))
    rate_needs_product = intent == "invoice" and not (state.get("active_sku") or has_no or order_ctx) and bool(RATE_ASK_RE.search(text))
    return {"intent": intent, "risk_level": risk, "needs_order": needs_order, "multi_hop": multi_hop,
            "rate_needs_product": rate_needs_product, "identity_verified": state.get("identity_verified", False)}

def verify_identity(state: State) -> dict:
    text, from_link = state.get("normalized") or "", bool(state.get("from_order_link"))
    orders, phones = ORDER_NO_RE.findall(text), PHONE_TAIL_RE.findall(text)
    if not orders or (not from_link and not phones):
        return {"identity_verified": False}
    payload = {"order_no": orders[-1], **({} if from_link else {"phone_tail": phones[-1]})}
    res = call_tool("get_order", payload)
    if res["ok"] and res["result"].get("found"):
        # 不回填 active_sku，避免 retrieve 强制置顶商品 chunk 污染检索（§44）
        return {"identity_verified": True, "order_ctx": res["result"]}
    reason = (res.get("result") or {}).get("reason")
    return {"identity_verified": False, "identity_failed": reason == "identity_mismatch",
            "order_not_found": reason == "order_not_found"}

def ask_info(state: State) -> dict:
    if state.get("order_not_found"):
        return {"gate_decision": "block", "handoff_reason": "order_not_found", "pending_slot": "order_no",
                "final_answer": "未查到这笔订单，请核对订单链接或订单号后重新发送。"}
    if state.get("identity_failed"):
        return {"gate_decision": "block", "handoff_reason": "identity_mismatch", "pending_slot": "phone_tail",
                "final_answer": "订单号与下单手机号后四位对不上。请直接发送订单链接，或核对后重新提供下单手机号后四位。"}
    text = state.get("normalized") or ""
    has_no, has_phone = bool(ORDER_NO_RE.search(text)), bool(PHONE_TAIL_RE.search(text))
    if has_no and not has_phone:
        return {"gate_decision": "block", "handoff_reason": "identity_required", "pending_slot": "phone_tail",
                "final_answer": "为了保护您的账户安全，请直接发送订单链接，或补充下单手机号后四位，我帮您查询这笔订单。"}
    return {"gate_decision": "block", "handoff_reason": "identity_required", "pending_slot": "order_no",
            "final_answer": "请直接发送您的订单链接，或提供订单号和下单手机号后四位，我帮您查询这笔订单。"}

def retrieve(state: State) -> dict:
    text, intent = state.get("normalized") or "", state.get("intent") or "other"
    cat_term = ""
    # 纯查订单不回填商品类目：否则食品订单会命中 faq-007「食品能退吗」破坏 fact_only 判定（§55）
    if intent != "order_status" and (m := ORDER_NO_RE.search(text)):
        row = db.one("SELECT p.category AS category FROM orders o JOIN products p ON p.sku_id = o.sku_id WHERE o.order_no = ?", (m.group(0),))
        cat_term = CATEGORY_CN.get(row["category"], "") if row else ""
    extra = " ".join(x for x in (cat_term, expand_query(text)) if x)
    docs = retrieve_and_rerank(f"{text} {extra}".strip() if extra else text, intent=intent)
    if (sku := state.get("active_sku")) and (hit := get_chunk(f"sku-{sku}")):
        hit["rerank_score"] = 0.95
        docs = ([hit] + [d for d in docs if d["chunk_id"] != hit["chunk_id"]])[:5]
    return {"reranked": docs, "retrieval_extra": extra}

def clarify_invoice_rate(state: State) -> dict:
    """只问税率、没给商品：全店税率唯一直接答，不唯一追问商品。"""
    rates = [int(r["tax_rate"]) for r in db.rows("SELECT DISTINCT tax_rate FROM products WHERE invoice_special = 1 ORDER BY tax_rate")]
    lines = ["17% 不是现行专票税率。"] if re.search(r"17\s*个?点|17\s*%", state.get("normalized") or "") else []
    if len(rates) == 1:
        lines.append(f"本店可开专票的商品统一按 {rates[0]}% 开具。")
        reason = "rate_uniform"
    else:
        span = "、".join(f"{r}%" for r in rates)
        lines += ["不同商品的专票税率不一样，需要先确认是哪件商品。", "请告诉我商品编号（如 SKU-A001）或订单号，我帮您确认这一单。",
                  f"参考：可开专票的商品现行税率为 {span}；代销、清仓、散装、赠品等仅支持电子普通发票。"]
        reason = "need_product"
    return {"final_answer": "\n".join(lines), "citations": [], "confidence": 0.0, "gate_decision": "low", "handoff_reason": reason}

def agent(state: State) -> dict:
    trace = list(state.get("agent_trace") or [])
    if len(trace) >= config.MAX_AGENT_STEPS:
        return {"agent_trace": trace}
    order, text, intent = state.get("order_ctx") or {}, state.get("normalized") or "", state.get("intent")
    if intent == "return_eligibility" and order:
        reason = next((r for r, ks in _RETURN_REASONS if any(k in text for k in ks)), "no_reason")
        res = call_tool("check_return_eligibility", {"order_no": order["order_no"], "reason": reason, "category": order.get("category"), "received_days": order.get("received_days")})
        trace.append({"tool": "check_return_eligibility", "args": {"reason": reason}, "result": res})
    elif intent == "logistics" and order:
        trace.append({"tool": "get_logistics", "args": {}, "result": call_tool("get_logistics", {"order_no": order["order_no"]})} if order.get("tracking_no")
                     else {"tool": "get_order", "args": {}, "result": {"ok": True, "tool": "get_order", "result": order}})
    elif intent == "order_status" and order:
        trace.append({"tool": "get_order", "args": {"order_no": order["order_no"]}, "result": {"ok": True, "tool": "get_order", "result": order}})
    elif intent == "invoice" and (sku := state.get("active_sku") or order.get("sku_id")):
        trace.append({"tool": "get_invoice_info", "args": {"sku_id": sku}, "result": call_tool("get_invoice_info", {"sku_id": sku})})
    return {"agent_trace": trace}

def _citable_docs(state: State) -> list[dict]:
    """已有工具事实且 top1/top2 覆盖率拉不开时一条都不引（§33）；SKU 直达靠 rerank>=0.9 豁免。"""
    docs = state.get("reranked") or []
    gap = 1.0 if len(docs) < 2 else docs[0].get("term_coverage", 0.0) - docs[1].get("term_coverage", 0.0)
    if _tool_evidence(state) and gap < MIN_COVERAGE_GAP:
        return []
    return [d for d in docs if d.get("rerank_score", 0.0) >= 0.9 or d.get("term_coverage", 0.0) >= MIN_CITE_COVERAGE][:MAX_CITE_DOCS]

def _clip_to_query(text: str, q_terms: set[str]) -> str:
    sents = [s for s in re.split(r"(?<=[。！？；])", text) if s.strip()]
    if len(sents) <= 1:
        return text
    scored = [(len(set(content_terms(s)) & q_terms), s) for s in sents]
    best = max(n for n, _ in scored)
    return ("".join(s for n, s in scored if n >= max(1, best * 0.6)) or text) if best else text

def _offline_compose(state: State) -> tuple[str, list[str]]:
    facts = _facts_from_trace(state.get("agent_trace") or [])
    q_terms = set(content_terms(f"{state.get('normalized') or state.get('raw_input') or ''} {state.get('retrieval_extra') or ''}"))
    parts, cites, last = ([facts] if facts else []), [], ""
    for d in _citable_docs(state):
        raw = re.sub(r"^问：.*?\n答：", "", re.sub(r"^[一二三四五六七八九十百]+[、.．]\s*", "", d["text"]).strip(), flags=re.S).strip()
        if last and difflib.SequenceMatcher(None, last, raw).ratio() > 0.6:
            continue
        last = raw
        parts.append(f"{_clip_to_query(raw, q_terms)}[{d['chunk_id']}]")
        cites.append(d["chunk_id"])
        if len(cites) >= 2:
            break
    return "\n".join(parts), cites

def _facts_from_trace(trace: list[dict]) -> str:
    lines: list[str] = []
    for step in trace:
        if not (res := step.get("result", {})).get("ok"):
            continue
        d, tool = res["result"], step["tool"]
        if tool == "check_return_eligibility":
            if d.get("eligible"):
                lines.append(f"这笔订单签收 {d['received_days']} 天，在 {d['window_days']} 天窗口内，运费由{'卖家' if d['shipping_payer'] == 'seller' else '买家'}承担。")
                if d.get("conditions"):
                    lines.append(f"需要满足：{d['conditions']}。")
            else:
                lines.append(f"很抱歉，这笔订单不符合退换条件：{d.get('explain', d.get('reason'))}。")
        elif tool == "get_logistics" and d.get("found"):
            lines.append(f"您的包裹由{d['carrier']}承运，运单号 {d['tracking_no']}，当前状态：{_STATUS_CN.get(d.get('status'), d.get('status'))}。")
        elif tool == "get_order" and d.get("order_no"):
            s = f"订单 {d.get('order_no')}（{d.get('title', '')}）当前状态：{_STATUS_CN.get(d.get('status'), d.get('status'))}"
            s += (f"，已签收 {d['received_days']} 天" if d.get("received_days") is not None else "")
            s += (f"，由{d['carrier']}承运，运单号 {d['tracking_no']}" if d.get("carrier") and d.get("tracking_no") else "")
            lines.append(s + "。")
        elif tool == "get_invoice_info" and d.get("found"):
            lines.append(d["summary"] + "。")
            if d.get("special_invoice"):
                lines.append("专用发票需提供营业执照、开户许可证、一般纳税人资格证明，审核通过后 3 个工作日内开具。")
    return "\n".join(lines)

def build_compose_messages(state: State) -> list[dict[str, str]]:
    context = "\n\n".join(f"[{d['chunk_id']}] {d['text']}" for d in (state.get("reranked") or []))
    facts = _facts_from_trace(state.get("agent_trace") or [])
    context = context or ("（无。已有业务事实就直接陈述，不要提「缺少资料」或主动转人工）" if facts else "（无）")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"用户问题：{state.get('normalized')}\n\n业务事实：{facts or '无'}\n\n可引用资料：\n{context}"}]

def fix_order_no(state: State, text: str) -> str:
    return re.sub(r"SO\d{12,}", o, text) if (o := (state.get("order_ctx") or {}).get("order_no")) else text

def extract_citations(text: str, allowed: set[str] | None = None) -> list[str]:
    return [i for i in dict.fromkeys(re.findall(r"\[([a-zA-Z0-9_\-]+)\]", text)) if allowed is None or i in allowed]

def citation_ids(state: State, text: str) -> list[str]:
    return extract_citations(text, {d["chunk_id"] for d in (state.get("reranked") or [])})

def pick_model(state: State) -> str:
    return (config.LLM_MODEL_SMALL or config.LLM_MODEL) if (state.get("risk_level") or "L0") in ("L0", "L1") and not state.get("multi_hop") else config.LLM_MODEL

def looks_cut(text: str) -> bool:
    return bool(text) and not text.rstrip().endswith(("。", "！", "？", "…", "）", ")", "]", "”"))

def offline_draft(state: State) -> tuple[str, list[str]]:
    """无模型或模型异常时的确定性草稿（工具事实 + 够格政策原文）。"""
    draft, citations = _offline_compose(state)
    if order := (state.get("order_ctx") or {}):
        draft = f"订单 {order['order_no']}（{order.get('title', '')}）：" + draft
    return draft, citations

def compose(state: State) -> dict:
    if llm.available():
        model = pick_model(state)
        for _ in range(2):
            draft = llm.chat(build_compose_messages(state), model=model, temperature=0.0, max_tokens=config.COMPOSE_MAX_TOKENS)
            if not draft:  # 接口异常/空返回立即回落模板，不再白等第二次超时
                break
            if not looks_cut(draft):
                draft = fix_order_no(state, draft)
                return {"draft_answer": draft, "citations": citation_ids(state, draft), "model_used": model}
    draft, citations = offline_draft(state)
    return {"draft_answer": draft, "citations": citations, "model_used": "offline-template"}

def _retrieval_agreement(query: str, base_docs: list[dict], extra: str = "") -> float:
    if not base_docs:
        return 0.0
    k = min(AGREE_TOP_N, len(base_docs))
    ranked = sorted(base_docs, key=lambda d: d["heuristic_score"], reverse=True) if base_docs[0].get("heuristic_score") is not None else base_docs
    base_set = {d["chunk_id"] for d in ranked[:k]}
    variants = [" ".join(core)] if (core := [t for t in content_terms(query) if not is_identifier(t)]) else []
    if len(clauses := [c.strip() for c in re.split(r"[，。？！,?!;；]", query) if c.strip()]) >= 2:
        q_cl = [c for c in clauses if any(m in c for m in _QUESTION_HINTS)]
        variants.append(max(q_cl, key=len) if q_cl else clauses[-1])
    scores = []
    for v in (v for v in variants if v and v != query.strip()):
        vq = f"{v} {extra}".strip() if extra else v
        if ids := {d["chunk_id"] for d in rerank(vq, get_index().search(vq, top_k=k * 2), use_cross=False)[:k]}:
            scores.append(len(base_set & ids) / len(base_set | ids))
    if scores:
        return sum(scores) / len(scores)
    return max(0.0, min(1.0, (base_docs[0].get("rerank_score", 0.0) - base_docs[1].get("rerank_score", 0.0)) / 0.3)) if len(base_docs) >= 2 else 0.5

def gate(state: State) -> dict:
    text, risk, docs = state.get("draft_answer") or "", state.get("risk_level") or "L0", state.get("reranked") or []
    cites, tool_ev, citable = set(citation_ids(state, text)), _tool_evidence(state), _citable_docs(state)
    denom = min(MAX_CITE_DOCS, len(citable)) + tool_ev
    coverage = min(1.0, (len(cites) + tool_ev) / denom) if denom else 0.0
    agreement = _retrieval_agreement(state.get("normalized") or state.get("raw_input") or "", docs, extra=state.get("retrieval_extra") or "")
    terms, facts = set(content_terms(text)), _facts_from_trace(state.get("agent_trace") or [])
    ev = " ".join([d.get("text", "") for d in docs if d["chunk_id"] in cites] + ([facts] if facts else []))
    parts = {
        "rerank_top1": round(docs[0].get("rerank_score", 0.0) if docs else 0.0, 4),
        "citation_coverage": round(coverage, 4),
        "self_consistency": round(sum(t in ev for t in terms) / len(terms) if terms and ev else 0.0, 4),
        "retrieval_agreement": round(agreement, 4),
        "risk_penalty": config.RISK_PENALTY.get(risk, 0.0),
    }
    w, vals = config.CONFIDENCE_WEIGHTS, {**parts, "risk": 1 - parts["risk_penalty"]}
    # 纯工具事实（无该引资料）时检索类因子不适用，按剩余因子重归一
    keys = ("citation_coverage", "self_consistency", "risk") if (tool_ev and not citable) else tuple(w)
    confidence = sum(w[k] * vals[k] for k in keys) / (sum(w[k] for k in keys) if len(keys) < len(w) else 1.0)
    parts["total"] = round(confidence, 4)
    hard_block = (
        "answer_contains_money_promise" if MONEY_PROMISE_RE.search(text) else
        "answer_contains_time_promise" if TIME_PROMISE_RE.search(text) else
        "answer_without_citation" if risk in ("L0", "L1") and docs and not cites and not tool_ev else None
    )
    scale = config.GATE_THRESHOLD_CROSS if docs and docs[0].get("cross_score") is not None else config.GATE_THRESHOLD
    decision = "block" if hard_block else ("low" if confidence < scale.get(risk, 0.65) else "pass")
    return {"confidence": parts["total"], "confidence_parts": parts, "gate_decision": decision,
            "handoff_reason": hard_block or ("low_confidence" if decision == "low" else None)}

def handoff(state: State) -> dict:
    reason, order = state.get("handoff_reason") or "unspecified", state.get("order_ctx") or {}
    res = call_tool("handoff_to_human", {
        "reason": reason[:100], "priority": {"L3": "P0", "L2": "P1"}.get(state.get("risk_level"), "P2"),
        "order_no": order.get("order_no"), "summary": f"用户问题：{(state.get('normalized') or '')[:120]}；触发原因：{reason}"[:200],
    })
    ticket_id, sla = (res["result"]["ticket_id"], res["result"].get("sla_minutes")) if res.get("ok") else (None, None)
    if state.get("draft_answer"):
        try:
            db.execute("INSERT INTO review_queue (session_id, query, draft_answer, citations, confidence, risk_level, reason, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)",
                       (state.get("session_id", ""), state.get("normalized", ""), state.get("draft_answer", ""),
                        json.dumps(state.get("citations") or [], ensure_ascii=False), float(state.get("confidence") or 0.0),
                        state.get("risk_level", "L0"), reason, dt.date.today().isoformat()))
        except Exception:
            pass
    if reason in _FIXED_HANDOFF_ANSWERS:
        answer = _FIXED_HANDOFF_ANSWERS[reason] + (f"（工单号 {ticket_id}）" if ticket_id else "")
    else:
        answer = "这个问题需要人工同事为您处理，我已经登记并转接。" + (f"工单号 {ticket_id}" + (f"，预计 {sla} 分钟内联系您。" if sla else "。") if ticket_id else "")
    return {"ticket_id": ticket_id, "final_answer": answer, "gate_decision": "block", "confidence": 0.0, "confidence_parts": state.get("confidence_parts", {})}

def respond(state: State) -> dict: return {"final_answer": state.get("draft_answer", "")}
