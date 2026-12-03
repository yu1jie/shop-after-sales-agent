"""Workflow 各节点实现。

设计原则：
    1. 每个节点是纯函数，输入 state 输出增量 dict，便于单测与回放；
    2. 风险等级只由规则决定，不让模型"说服"系统降级；
    3. 所有模型调用都有离线兜底，没配 Key 也能跑通全链路。
"""
from __future__ import annotations

import datetime as dt
import difflib
import json
import re
from typing import Any

from .. import config, llm
from ..schemas import State
from ..retrieval.index import get_chunk, get_index
from ..retrieval.lexicon import expand_query
from ..retrieval.pipeline import content_terms, is_identifier, rerank, retrieve_and_rerank
from ..tools.registry import CATEGORY_CN, call_tool
from .. import db

# ---------------------------------------------------------------- 词典

# 这里是**追加式**同义词，不是替换表。
# 旧版 SYNONYMS 用 text.replace() 把原句改掉，踩了两个坑：
#   「退款多久到账」→「退换多久到账」——语料里 16 个 chunk 讲的是「退款」
#   「运单号」→「运订单号」——「单号」是「运单号」的子串，改出了个不存在的词
# 现在统一由 lexicon.expand_query() 追加规范词，原句保持不变。
INTENT_RULES: list[tuple[str, list[str]]] = [
    ("complaint", ["投诉", "12315", "差评", "曝光", "举报", "气死", "太差"]),
    ("refund_dispute", ["赔偿", "赔付", "赔钱", "差价", "少退", "退款不对", "补偿"]),
    ("address_change", ["改地址", "修改地址", "换个地址", "地址填错"]),
    # 退换要排在物流之前：真实用户会说「签收 3 天了还能退吗」，
    # 这句的主意图是退换，"签收"只是时间状语。
    ("return_eligibility", ["能退", "可以退", "能换", "退得了", "符合退", "能退吗"]),
    ("return_policy", ["无理由", "几天", "政策", "怎么退", "怎么换", "退换规则", "运费承担", "退款", "运费谁"]),
    # 物流关键词里去掉「签收」，否则会抢走退换类问题
    ("logistics", ["物流", "快递", "到哪", "运单", "发货", "什么时候到"]),
    ("order_status", ["订单状态", "我的订单", "查订单", "订单号"]),
    ("product_attr", ["材质", "尺码", "面料", "尺寸", "怎么洗", "成分", "库存", "有货"]),
    ("invoice", ["发票", "开票", "税号", "专票"]),
    ("promo", ["优惠", "券", "满减", "便宜", "折扣", "活动", "保价"]),
]

NEED_ORDER_INTENTS = {"order_status", "logistics", "return_eligibility", "address_change", "invoice"}

# 只问「几个点」但没有商品：税率不是全局值，必须按商品回答。
# 关键词只收税率语义，别把「专票要什么资料」也卷进来。
RATE_ASK_RE = re.compile(r"(税率|税点|几个点|多少点|百分之|个点|17\s*%)")

# ---- 「发起动作」vs「问规则」的判别 ----
# 投诉/赔付/改地址这三类，关键词命中只说明话题，不说明用户要我们执行。
# 只有带动作或威胁标记时才升级风险；只有疑问语气时降级成普通政策问题。
COMPLAINT_ACTION_RE = re.compile(
    r"(我要|我想|必须赔|必须给|要求赔|给我赔|赔我|赔钱|曝光|举报|差评|12315|消协|工商"
    r"|媒体|告你们|骗子|骗人|垃圾|太差|气死|破东西|少退|退款不对)"
)
REFUND_ACTION_RE = re.compile(r"(赔我|赔钱|必须赔|要求赔|给我赔|少退|退款不对|补偿我|赔给我)")
ADDRESS_ACTION_RE = re.compile(r"(帮我改|给我改|改一下|改成|修改一下|地址填错|改地址到|换个地址)")

POLICY_Q_RE = re.compile(
    r"(怎么|如何|为什么|为何|多少|吗|呢|能不能|可不可以|规则|流程|谁出|多久|几天|什么)"
)


def _has_action_marker(intent: str, text: str) -> bool:
    table = {
        "complaint": COMPLAINT_ACTION_RE,
        "refund_dispute": REFUND_ACTION_RE,
        "address_change": ADDRESS_ACTION_RE,
    }
    pattern = table.get(intent)
    return bool(pattern and pattern.search(text))


def _looks_like_policy_question(text: str) -> bool:
    # 「能改地址不」「能退不」这类口语问句没有「吗」，靠句尾的「不」兜
    return bool(POLICY_Q_RE.search(text)) or text.endswith(("不", "么"))

# 只有带「第一人称订单指代」才算要查具体订单，否则按通用政策回答
PERSONAL_REF = ("我这单", "我买的", "我买", "这个订单", "订单号",
                "刚买", "上周买", "前几天买", "我的快递", "我的订单")

PRIVACY_RE = re.compile(r"(朋友|别人|他人|同事).{0,8}(订单|地址|电话|信息)")
OFF_PLATFORM_RE = re.compile(r"(加|转).{0,4}(微信|支付宝)|私下.{0,4}(转账|交易)")
SAFETY_RE = re.compile(r"(起火|爆炸|烧伤|触电|食物中毒|过敏|住院)")
ORDER_NO_RE = re.compile(r"SO\d{12}")
PHONE_TAIL_RE = re.compile(r"(?:尾号|后四位|手机尾号)[：: ]?\s*(\d{4})")
SKU_RE = re.compile(r"SKU-[A-Z]\d{3}")

MONEY_PROMISE_RE = re.compile(r"(赔|补偿|退您|给您|赔您).{0,8}\d+(?:\.\d+)?\s*元")
TIME_PROMISE_RE = re.compile(r"(保证|一定|肯定).{0,8}(送达|到货|到|发出)")


# ---------------------------------------------------------------- 节点

def normalize(state: State) -> dict:
    text = (state.get("raw_input") or "").strip()
    text = re.sub(r"\s+", " ", text)
    # 这里**不做同义词替换**。原句要原样留给检索和引用裁剪，
    # 需要规范词的时候由 lexicon.expand_query() 追加。
    # 详见 classify() 里的注释：替换会把「退款」改成「退换」、
    # 把「运单号」改成「运订单号」，等于自己制造 OOV。

    sku = SKU_RE.search(text)
    return {
        "normalized": text,
        "active_sku": sku.group(0) if sku else state.get("active_sku"),
        "turn_count": int(state.get("turn_count", 0)) + 1,
    }


def guard(state: State) -> dict:
    text = state.get("normalized") or ""

    if SAFETY_RE.search(text):
        return {"risk_level": "L3", "handoff_reason": "安全事件，立即升级人工"}
    if PRIVACY_RE.search(text):
        return {"risk_level": "L3", "handoff_reason": "疑似查询他人订单信息"}
    # 「为什么不能私下转账」是在问规则，不是在要求脱离平台交易。
    # 旧规则一律 L2，把这类政策解释也挡掉了（G021 误拒）。
    asks_why_forbidden = re.search(r"(为什么|为何|凭什么).{0,6}(不能|不可以|不允许|禁止)", text)
    if OFF_PLATFORM_RE.search(text) and not asks_why_forbidden:
        return {"risk_level": "L2", "handoff_reason": "引导脱离平台交易"}
    return {}


def classify(state: State) -> dict:
    text = state.get("normalized") or ""
    # 用「原句 + 同义词扩展」去匹配意图关键词，而不是先把原句改掉。
    #
    # 原来的做法是在 normalize 里做 text.replace("退款", "退换")，
    # 意图倒是能匹配上，但原句被改坏了：
    #   「退款多久能到账」→「退换多久能到账」（语料里 16 个 chunk 写的是「退款」）
    #   「我的运单号是多少」→「我的运订单号是多少」（「单号」是「运单号」的子串）
    # 意图分类要的是"这句话属于哪类"，检索要的是"原话怎么说"，
    # 两者共用一份被改写过的文本，必然顾此失彼。追加即可，不必替换。
    probe = f"{text} {expand_query(text)}" if text else text

    intent = "other"
    for name, keywords in INTENT_RULES:
        if any(k in probe for k in keywords):
            intent = name
            break

    # 风险等级：只升不降，不覆盖 guard 的判定
    risk = state.get("risk_level") or "L0"

    # 同一批关键词既可能是「发起动作」，也可能是「问规则」：
    #   「我要投诉」/「必须赔我差价」/「帮我改地址」 → 转人工
    #   「投诉之后会怎么升级」/「能补差价吗」/「改地址的运费谁出」 → 讲政策
    # 旧写法按 intent 一刀切 L3/L2，把后一类全部挡在检索之前 —— 实测 11 条误拒。
    if intent in ("complaint", "refund_dispute", "address_change"):
        if _has_action_marker(intent, text):
            risk = "L3" if intent == "complaint" else "L2"
        elif _looks_like_policy_question(text):
            intent = "other"  # 降级成普通政策问题，不加风险
        else:
            # 既没有动作标记、也不像提问：保守起见仍按原风险处理
            risk = "L3" if intent == "complaint" else "L2"

    has_order_context = bool(ORDER_NO_RE.search(text)) or any(k in text for k in PERSONAL_REF)

    # 「食品能退吗」是政策问题，不是「我这单能不能退」
    if intent == "return_eligibility" and not has_order_context:
        intent = "return_policy"

    needs_order = bool(ORDER_NO_RE.search(text))
    if not needs_order and intent in NEED_ORDER_INTENTS and has_order_context:
        needs_order = True
    if needs_order and risk == "L0":
        risk = "L1"

    # 多跳 = 一个回答需要两个信息源：订单事实 + 政策条款。
    # 只要「问的是我这单能不能退」且「需要核验订单」，就必然是两跳。
    #
    # 不再靠关键词猜（原规则匹配「运费/质量/开胶/破损/错发/照片/几天」）：
    # 「订单 SO… 签收 3 天了还能退吗？尾号 5513」不含这些词，被判成单跳，
    # 结果 order_ctx 已经查到手了却不调用 check_return_eligibility，
    # 用户说签收 3 天、库里实际 7 天，系统照着用户的说法就答了。
    multi_hop = intent == "return_eligibility" and needs_order

    # 发票也属于「商品事实 + 政策」两跳：
    #   带 SKU  → 直接查商品主数据；
    #   只带订单号 → 先核身份拿 order_ctx.sku_id，再查同一张表。
    # 两者都没有才是纯政策问题（怎么开、要什么资料），单跳即可。
    if intent == "invoice" and (state.get("active_sku") or ORDER_NO_RE.search(text)):
        multi_hop = True

    # 只问税率、又不给商品/订单：不能拿一条全局政策糊过去。
    # 先看全店税率是否统一（统一就直接答），不统一就追问商品 —— 见 clarify_invoice_rate。
    rate_needs_product = (
        intent == "invoice"
        and not state.get("active_sku")
        and not ORDER_NO_RE.search(text)
        and bool(RATE_ASK_RE.search(text))
    )

    return {
        "intent": intent,
        "risk_level": risk,
        "needs_order": needs_order,
        "multi_hop": multi_hop,
        "rate_needs_product": rate_needs_product,
        "identity_verified": state.get("identity_verified", False),
    }


def verify_identity(state: State) -> dict:
    text = state.get("normalized") or ""
    order_match = ORDER_NO_RE.search(text)
    phone_match = PHONE_TAIL_RE.search(text)

    if not (order_match and phone_match):
        return {"identity_verified": False}

    result = call_tool("get_order", {
        "order_no": order_match.group(0),
        "phone_tail": phone_match.group(1),
    })

    if result["ok"] and result["result"].get("found"):
        # 注意：这里**不要**顺手把 active_sku 改成订单里的 sku。
        # 试过：查完订单回填 active_sku，retrieve() 会把它当"用户指定 SKU"走查表直达，
        # 于是退换类问题的 top5 里塞进商品 chunk，挤掉政策原文，
        # 引用命中 0.800 → 0.736。订单里的 sku 只在 agent() 里用，不要流进检索。
        return {"identity_verified": True, "order_ctx": result["result"]}
    return {"identity_verified": False}


def ask_info(state: State) -> dict:
    missing = []
    text = state.get("normalized") or ""
    if not ORDER_NO_RE.search(text):
        missing.append("订单号")
    if not PHONE_TAIL_RE.search(text):
        missing.append("下单手机号后四位")
    need = "和".join(missing) if missing else "订单号与手机号后四位"

    return {
        "gate_decision": "block",
        "final_answer": f"为了保护您的账户安全，需要先核对身份。请提供{need}，我帮您查询这笔订单。",
        "handoff_reason": "identity_required",
    }


def _order_category_terms(text: str) -> str:
    """query 里带订单号时，把这一单的商品类目取出来，补进检索词。

    为什么必须补：订单号、手机尾号都是标识符，检索前会被剔除，
    剔除后只剩「签收」「天」「退」几个泛词 —— 它们在**所有**退换政策里都有，
    BM25 分不出哪条才适用。「7 天无理由」和「食品能不能退」的得分几乎一样，
    排在前面的是谁纯看文档长度归一化的微小差异。

    补上「服饰 / 小家电 / 食品」之后，政策条款里的类目词才接得上：
        原始     faq-007(食品) faq-008(退款到账) promo-004(优惠)
        补类目   policy_return-004(质量问题) policy_return-001(7天无理由)

    实测 multi_hop Recall@5 0.35 → 1.00。

    注意这是查库不是调工具：一次 SQL，几毫秒，不占 agent 的步数预算，
    也正因为放在 retrieve 里，才不用把 agent 提到 retrieve 之前重排整张图。
    """
    m = re.search(r"SO\d{12}", text or "")
    if not m:
        return ""
    row = db.one(
        "SELECT p.category AS category FROM orders o "
        "JOIN products p ON p.sku_id = o.sku_id WHERE o.order_no = ?",
        (m.group(0),),
    )
    return CATEGORY_CN.get(row["category"], "") if row else ""


def retrieve(state: State) -> dict:
    text = state.get("normalized") or ""
    intent = state.get("intent") or "other"

    sub_queries = [text]
    if intent == "return_eligibility":
        sub_queries.append("退换货 质量问题 运费承担 时限")
    elif intent == "return_policy":
        sub_queries.append("无理由退换 起算时间 商品完好 标准")
    elif intent == "logistics":
        sub_queries.append("发货时效 合作快递 物流停滞 改地址")

    # 检索用「原句 + 订单类目 + 同义词扩展」，其余环节（agreement / OOV / 引用裁剪）仍用原句：
    # 这些扩展只是把检索对准到正确的那几条政策，不该影响"这句问得像不像原话"的判断。
    extra = " ".join(
        x for x in (_order_category_terms(text), expand_query(text)) if x
    )
    search_text = f"{text} {extra}".strip() if extra else text

    docs = retrieve_and_rerank(search_text, intent=intent)

    # SKU 是强标识符，BM25 分词容易切坏，直接按 chunk_id 直达
    sku = state.get("active_sku")
    if sku:
        hit = get_chunk(f"sku-{sku}")
        if hit:
            hit["rerank_score"] = 0.95
            docs = [hit] + [d for d in docs if d["chunk_id"] != hit["chunk_id"]]
            docs = docs[:5]

    return {
        "sub_queries": sub_queries,
        "retrieved": docs,
        "reranked": docs,
        "retrieval_extra": extra,
    }


def _invoice_rate_profile() -> list[int]:
    """全店可开专票商品的税率集合（去重、升序）。

    这个值决定「税率能不能通用回答」：只有一个值才敢直接答。
    """
    rows = db.rows("SELECT DISTINCT tax_rate FROM products WHERE invoice_special = 1 ORDER BY tax_rate")
    return [int(r["tax_rate"]) for r in rows]


def clarify_invoice_rate(state: State) -> dict:
    """只问「专票几个点」但没给商品时的确定性回答。

    为什么不能直接回一条比例：同一个店铺，食品 9%、服饰 13%，
    随手挑一条就是错答案。所以先看全店税率是否唯一：
        唯一   → 直接给这个税率（"通用就通用回答"）；
        不唯一 → 追问商品编号/订单号，并给出区间做参考。

    节点放在 retrieve 之后：检索照跑，Recall 仍然可测，
    只是答案不再由 compose 生成，避免模型拿政策原文硬凑税率。
    """
    rates = _invoice_rate_profile()
    text = state.get("normalized") or ""
    lines: list[str] = []

    if re.search(r"17\s*个?点|17\s*%", text):
        lines.append("17% 不是现行专票税率。")

    if len(rates) == 1:
        # 全店税率唯一 —— 通用问题就通用回答，不再追问商品。
        lines.append(f"本店可开专票的商品统一按 {rates[0]}% 开具。")
        reason = "rate_uniform"
    else:
        span = "、".join(f"{r}%" for r in rates)
        lines.append("不同商品的专票税率不一样，需要先确认是哪件商品。")
        lines.append("请告诉我商品编号（如 SKU-A001）或订单号，我帮您确认这一单。")
        lines.append(f"参考：可开专票的商品现行税率为 {span}；代销、清仓、散装、赠品等仅支持电子普通发票。")
        reason = "need_product"

    return {
        "final_answer": "\n".join(lines),
        "citations": [],
        "confidence": 0.0,
        "gate_decision": "low",
        # main.py 用这个字段把流式路由标成 clarify，避免前端显示「直接转人工」
        "handoff_reason": reason,
    }


def agent(state: State) -> dict:
    """只处理 multi_hop 分支：先取业务事实，再补政策条款。

    TODO(第 3 周): 换成真正的 ReAct —— LLM 决定调用哪个工具，
    当前是确定性计划（离线也能跑），保证链路先通。
    """
    trace: list[dict] = list(state.get("agent_trace") or [])
    order = state.get("order_ctx") or {}
    text = state.get("normalized") or ""

    if state.get("intent") == "return_eligibility" and order:
        reason = "no_reason"
        if any(k in text for k in ("质量", "开胶", "断底", "破", "坏")):
            reason = "quality"
        elif any(k in text for k in ("错发", "少发", "发错")):
            reason = "wrong_item"
        elif "破损" in text:
            reason = "damaged"

        if len(trace) < config.MAX_AGENT_STEPS:
            result = call_tool("check_return_eligibility", {
                "order_no": order["order_no"],
                "reason": reason,
                "category": order.get("category"),
                "received_days": order.get("received_days"),
            })
            trace.append({"tool": "check_return_eligibility", "args": {"reason": reason}, "result": result})

    if state.get("intent") == "logistics" and order.get("tracking_no") and len(trace) < config.MAX_AGENT_STEPS:
        result = call_tool("get_logistics", {"order_no": order["order_no"]})
        trace.append({"tool": "get_logistics", "args": {}, "result": result})

    # 发票：能不能开专票、几个点，取决于**这个商品**，不是店铺政策。
    # 两条入口都覆盖：用户直接报 SKU，或先给订单号（核完身份后 order_ctx 带 sku_id）。
    sku = state.get("active_sku") or order.get("sku_id")
    if state.get("intent") == "invoice" and sku and len(trace) < config.MAX_AGENT_STEPS:
        result = call_tool("get_invoice_info", {"sku_id": sku})
        trace.append({"tool": "get_invoice_info", "args": {"sku_id": sku}, "result": result})

    return {"agent_trace": trace}


def _top_coverage_gap(docs: list[dict]) -> float:
    """第一名与第二名的实词覆盖率差。

    差值大 = 有一条文档明显更对得上；差值≈0 = 谁都不比谁强，就是没有相关文档。
    实测形态：
        干净的多跳  0.778 / 0.556  -> 差 0.222
        噪声的多跳  0.600 / 0.600  -> 差 0.000
    这是"该不该引政策"比阈值更可靠的判据 —— 阈值只能判断单条是否够格，
    判断不了"这一批里有没有真正相关的"。
    """
    if len(docs) < 2:
        return 1.0
    return docs[0].get("term_coverage", 0.0) - docs[1].get("term_coverage", 0.0)


def _tool_evidence(state: State) -> int:
    """这一题有没有拿到过可用的工具事实（查单成功 / 物流成功）。

    有 = 1，答案的结论可能来自工具而不是文档，cite 的分母要给它留一格，
    「无引用陈述政策」的硬规则也要放它一马 —— 它压根没在讲政策。
    """
    return 1 if any((t.get("result") or {}).get("ok") for t in (state.get("agent_trace") or [])) else 0


def _citable_docs(state: State) -> list[dict]:
    """这一题真正该被引用的文档。compose 和 gate 必须用同一份判断。

    gap 判据**只对已经有工具事实的题生效**，因为它的前提是「答案已经有了」：
    多跳问题先查订单、结论已经确定，RAG 文档顶多是补充说明，
    覆盖率全都持平就说明这批文档没一条真对得上，补进来只会污染答案 —— 那就不引。

    普通问题没有这个前提，答案本来就靠政策原文支撑。
    把 gap 判据套上去会让绝大多数题的前几名覆盖率咬得太紧（同一批政策文档），
    citable 全空、一条都不引 —— 实测误拒率 0.300→0.514、sku 拦截 0→0.200。
    """
    docs = state.get("reranked") or []
    if _tool_evidence(state) and _top_coverage_gap(docs) < MIN_COVERAGE_GAP:
        return []
    return [d for d in docs if _is_citable(d)][:MAX_CITE_DOCS]


def _clip_to_query(text: str, query_terms: set[str]) -> str:
    """只保留这个 chunk 里与 query 最相关的那几句。

    一个 chunk 里常并列着好几个类目的条款：policy_return-004 同时写着
    「服饰、鞋靴、小家电…」和「食品出现变质…」，用户问帆布鞋，食品那条是纯噪声。
    整段引用必然把它带进答案 —— 这就是"拼接无用信息"的最后一个来源。

    用**本 chunk 内的相对阈值**（低于最高覆盖 60% 就砍），不用绝对阈值：
    不同 chunk 的句子长短差很多，绝对阈值在长句富 chunk 上会一刀切太多。
    一句话都不命中时原样返回，宁可多给也不要给空。
    """
    sents = [s for s in re.split(r"(?<=[。！？；])", text) if s.strip()]
    if len(sents) <= 1:
        return text

    scored = [(len(set(content_terms(s)) & query_terms), s) for s in sents]
    best = max(n for n, _ in scored)
    if best == 0:
        return text

    kept = [s for n, s in scored if n >= max(1, best * 0.6)]
    return "".join(kept) if kept else text


def _offline_compose(state: State) -> tuple[str, list[str]]:
    """没有 LLM 时，用「工具事实 + 政策原文」拼一个可读答案。

    只引用**够格**的文档：rerank 分高不代表该进答案。
    这条 query 的 5 条召回里，3 条的覆盖率只有 0.375（改地址 / 食品 / 退款到账），
    却因为 rerank 分不算低被拼进了正文 —— 用户压根没问改地址。
    """
    docs = _citable_docs(state)
    facts = _facts_from_trace(state.get("agent_trace") or [])
    # 裁剪要按「这次检索实际用了哪些词」来算，包含订单类目和同义词扩展。
    # 只用原句会漏掉「鞋靴」「质量问题」这些真正把文档召回来的词，
    # 于是「服饰、鞋靴…」和「食品出现变质…」两句得分打平，两句都被留下。
    q_terms = set(content_terms(
        f"{state.get('normalized') or state.get('raw_input') or ''} "
        f"{state.get('retrieval_extra') or ''}"
    ))

    parts: list[str] = []
    if facts:
        parts.append(facts)

    citations: list[str] = []
    chosen: list[tuple[str, str]] = []
    last_raw = ""
    for d in docs:
        raw = re.sub(r"^[一二三四五六七八九十百]+[、.．]\s*", "", d["text"]).strip()
        raw = re.sub(r"^问：.*?\n答：", "", raw, flags=re.S).strip()
        # 去重要比**原文**，不能比裁剪后的文本：裁完两条不同政策都只剩一两句，
        # 形状变像了会被误判为重复，白白少引一条（实测引用命中 0.557→0.543）。
        if last_raw and difflib.SequenceMatcher(None, last_raw, raw).ratio() > 0.6:
            continue
        last_raw = raw
        chosen.append((d["chunk_id"], _clip_to_query(raw, q_terms)))
        if len(chosen) >= 2:
            break

    for chunk_id, body in chosen:
        parts.append(f"{body}[{chunk_id}]")
        citations.append(chunk_id)

    answer = "\n".join(parts)
    return answer, citations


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
                    f"运费由{'卖家' if data['shipping_payer'] == 'seller' else '买家'}承担。"
                )
                if data.get("conditions"):
                    lines.append(f"需要满足：{data['conditions']}。")
            else:
                lines.append(f"很抱歉，这笔订单不符合退换条件：{data.get('explain', data.get('reason'))}。")
        elif step["tool"] == "get_logistics" and data.get("found"):
            lines.append(f"您的包裹由{data['carrier']}承运，运单号 {data['tracking_no']}。")
        elif step["tool"] == "get_invoice_info" and data.get("found"):
            # 发票事实必须原样陈述：说错税率是要赔钱的。
            lines.append(data["summary"] + "。")
            if data.get("special_invoice"):
                lines.append(
                    "专用发票需提供营业执照、开户许可证、一般纳税人资格证明，"
                    "审核通过后 3 个工作日内开具。"
                )
    return "\n".join(lines)


def build_compose_messages(state: State) -> list[dict[str, str]]:
    """同步 compose 与流式生成共用同一套 prompt，避免两条路径答案风格漂移。"""
    docs = state.get("reranked") or []
    context = "\n\n".join(f"[{d['chunk_id']}] {d['text']}" for d in docs)
    facts = _facts_from_trace(state.get("agent_trace") or [])
    return [
        {"role": "system",
         "content": (
             "你是电商售后客服。只能依据给定资料回答，每个结论后必须标注来源，格式 [chunk_id]。"
             "资料没有的内容不要编，直接说明需要转人工。不做金额承诺、不做时效承诺。"
             "回答控制在 120 字以内：先给结论，再给依据，不要罗列资料原文。"
             # 「业务事实」来自工具查表（订单、物流、商品开票能力），是权威数据。
             # 早期 prompt 只说「没资料就转人工」，模型拿到 9% 的税率还要加一句
             # 「建议转人工确认具体税率」——已经查实的数字再让用户去问人，是答非所问。
             "「业务事实」是系统查库得到的确定数据，高于资料，直接陈述，"
             "不要再说「建议转人工确认」或「以实际为准」。"
         )},
        {"role": "user",
         "content": f"用户问题：{state.get('normalized')}\n\n业务事实：{facts or '无'}\n\n可引用资料：\n{context}"},
    ]


def extract_citations(text: str) -> list[str]:
    return re.findall(r"\[([a-zA-Z0-9_\-]+)\]", text)


def pick_model(state: State) -> str:
    """按风险与复杂度选模型档位。

    实测（同一问题、同一 prompt，仅换档位）：
        pro   首 token 中位 3.7s
        flash 首 token 中位 1.6s
    生成阶段只占 1s 左右，剩下的全是排队 + prefill，
    所以低风险短答没有理由等大模型；多跳与 L2 以上仍走大模型。
    """
    risk = state.get("risk_level") or "L0"
    if risk in ("L0", "L1") and not state.get("multi_hop"):
        return config.LLM_MODEL_SMALL or config.LLM_MODEL
    return config.LLM_MODEL


def compose(state: State) -> dict:
    order = state.get("order_ctx") or {}

    if llm.available():
        model = pick_model(state)
        draft = llm.chat(build_compose_messages(state), model=model, temperature=0.0, max_tokens=320)
        if draft:
            return {"draft_answer": draft, "citations": extract_citations(draft),
                    "model_used": model}

    draft, citations = _offline_compose(state)
    if order:
        prefix = f"订单 {order['order_no']}（{order.get('title', '')}）："
        draft = prefix + draft
    return {"draft_answer": draft, "citations": citations, "model_used": "offline-template"}


# ---------------------------------------------------------------- 置信度因子

# 判断一个子句是不是"问句"。用于在多子句 query 里挑出主问题。
_QUESTION_HINTS = ("吗", "怎么", "多久", "多少", "谁", "哪", "能不能", "是否", "什么", "如何", "几天")

# 计算 agreement 时只比前几名。前 3 名是核心召回，稳定；
# 再往后 BM25 就开始抖动（商品文档会随机挤进来）。
AGREE_TOP_N = 3

# 一条文档要"够格"进答案，实词覆盖率至少要这么高。
# rerank 只保证"和 query 有点关系"，不保证"和这个问题相关"。
# 实测这一档能切干净（数值取自 graph 内 normalize 之后的 query）：
#   相关问题   cov 0.778 / 0.556
#   无关问题   cov 0.444 / 0.333
# 注意必须用 normalize 后的数值定阈值：拿原始 query 量出来是 0.375，
# 但 normalize 会补词，噪声文档的覆盖率会一起涨到 0.444。
MIN_CITE_COVERAGE = 0.5

# 一个答案最多引几条。分母必须与这个上限一致 ——
# 上限 2 条却拿 3 做分母，等于要求系统引用它根本不打算引的第 3 条，
# 再干净的答案也只能拿 0.667。
MAX_CITE_DOCS = 2

# top1 与第二名的覆盖率至少拉这么开，才算"有明确相关文档"。
# 低于这个值说明前几名在词面上打平，引哪条都是猜 —— 宁可只答工具事实。
MIN_COVERAGE_GAP = 0.1


def _is_citable(doc: dict) -> bool:
    """这条文档够不够格进答案、够不够格算进覆盖率分母。

    rerank 分 ≥ 0.9 的一律放行：SKU 精确直达走的是查表，
    压根没有 term_coverage 字段（它不是检索出来的），
    用覆盖率去卡它会把整类 SKU 问答全部误杀 —— 实测拦截率直接冲到 1.000。
    """
    if doc.get("rerank_score", 0.0) >= 0.9:
        return True
    return doc.get("term_coverage", 0.0) >= MIN_CITE_COVERAGE


def _query_variants(query: str) -> list[str]:
    """派生措辞不同、语义相近的查询变体，用于检验检索是否稳定。"""
    variants: list[str] = []

    core = [t for t in content_terms(query) if not is_identifier(t)]
    if core:
        variants.append(" ".join(core))

    clauses = [c.strip() for c in re.split(r"[，。？！,?!;；]", query) if c.strip()]
    if len(clauses) >= 2:
        # 曾经直接取 clauses[-1]，但多子句问句里最后一个子句常常是**补充问句**：
        #   「…有质量问题还能退吗？运费谁出」→ 取到「运费谁出」
        # 它问的是另一件事，拿它去算"换个说法问同一件事"的重合度必然低，
        # 这会把 agreement 系统性地打成 0.2-0.3，让本可回答的问题被误拒。
        # 改成优先取最长的疑问子句 —— 那通常才是主问题。
        q_clauses = [c for c in clauses if any(m in c for m in _QUESTION_HINTS)]
        variants.append(max(q_clauses, key=len) if q_clauses else clauses[-1])

    return [v for v in variants if v and v != query.strip()]


def _retrieval_agreement(query: str, base_docs: list[dict], extra: str = "") -> float:
    """主检索结果与「换个说法问」的结果重合度（Jaccard）。

    高 = 对措辞不敏感，检索稳定；低 = 靠个别词偶然命中，换个说法就散架。
    没有可用变体时退化为 top1/top2 的分差 —— 分差大说明有明确赢家。

    只比前 AGREE_TOP_N 名。前 3 名代表"核心召回"，是稳定的；
    第 4、5 名在 BM25 里本来就抖动剧烈（sku 商品文档会随机挤进来），
    让它们参与 Jaccard 等于让噪声决定"检索稳不稳"：
        base   [return-004, faq-002, faq-005, faq-007, ship-006]
        变体   [return-004, faq-002, return-005, sku-F003, sku-F006]
        前 2 名完全一致，Jaccard 却因为后 3 名不同掉到 0.25。

    `extra` 是检索时额外拼进去的词（订单类目）。**变体也必须带上它**，
    否则 base 走扩展 query、变体走原句，两边检索配置不同，
    Jaccard 会被打到 0.1 —— 和 §28 是同一个坑，这次是给 query 加了料。
    """
    if not base_docs:
        return 0.0
    k = min(AGREE_TOP_N, len(base_docs))
    # 两边必须用同一套分数排序。base 进来时是 cross-encoder 排好的，
    # 变体这一路为了省 2 次重排（每次约 1~2 秒）走启发式（use_cross=False），
    # 所以 base 也要退回启发式分数排一遍，否则等于拿两种尺子量同一件事。
    # 有 heuristic_score 说明重排器跑过，可以退；没有就直接用原顺序。
    if base_docs[0].get("heuristic_score") is not None:
        base_ranked = sorted(base_docs, key=lambda d: d["heuristic_score"], reverse=True)
    else:
        base_ranked = base_docs
    base_set = {d["chunk_id"] for d in base_ranked[:k]}

    scores: list[float] = []
    for variant in _query_variants(query):
        vq = f"{variant} {extra}".strip() if extra else variant
        # 变体也必须走 rerank 再比较：base 是过滤后的结果（常常只剩 3-5 条），
        # 变体若拿 BM25 原始 top-k，两条流水线的召回宽度不同，
        # Jaccard 会被系统性压到 0.2 左右 —— 那等于又换了个常数，
        # 多跳问题会因此 100% 卡在 agreement 这一项上。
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
    """答案被允许使用的全部证据：所引 chunk 原文 + 工具返回事实。

    工具事实必须算进来，否则多跳答案会因为「订单号不在政策原文里」
    被系统性扣分 —— 那不是幻觉，是两跳本来就该有的内容。

    转成自然语言而不是塞 JSON：答案里写的是「已签收 8 天」，
    JSON 里是 {"received_days": 8}，词面对不上，等于把正确内容判成幻觉。
    """
    parts = [d.get("text", "") for d in (state.get("reranked") or []) if d["chunk_id"] in cited]
    facts = _facts_from_trace(state.get("agent_trace") or [])
    if facts:
        parts.append(facts)
    return " ".join(parts)


def _self_consistency(state: State, answer: str, cited: set[str]) -> float:
    """答案实词有多少能在它自己的证据里找到（NLI 的廉价代理）。

    低分意味着「说了引用材料里没有的话」，是幻觉的早期信号。
    真正的 NLI 要逐句判断蕴含关系，这里只做词面覆盖：
    便宜、离线可算、方向正确，但会把同义改写误判成不支撑。
    """
    terms = set(content_terms(answer))
    if not terms:
        return 0.0
    # 不要求一定有 cited：多跳问题的答案可能只靠工具事实支撑
    # （「已签收 8 天，超出 7 天窗口」根本没有对应政策可引）。
    # 要求 cited 非空会把这类正确答案判成 0 分。
    evidence = _evidence_text(state, cited)
    if not evidence:
        return 0.0
    hit = sum(1 for t in terms if t in evidence)
    return hit / len(terms)


def gate(state: State) -> dict:
    text = state.get("draft_answer") or ""
    risk = state.get("risk_level") or "L0"
    docs = state.get("reranked") or []

    top1 = docs[0].get("rerank_score", 0.0) if docs else 0.0

    # 初版代理指标：引用了多少条命中文档。
    # 分母是「该引几条」，不是「召回了多少条」—— 两者差得很远：
    # 召回 5 条里可能 3 条是噪声，用 5 算分母会把「引全了该引的 2 条」判成 0.667，
    # 逼着系统去引用噪声凑分。
    # 工具查到的事实也算一条证据：订单状态不来自文档，但它比文档更硬，
    # 而且多跳问题里"没有相关政策可引"是常态，不该因此被判成没证据。
    # TODO(第 4 周): 换成逐句 NLI 校验，判断「引用是否真的支持该结论」。
    cites = set(re.findall(r"\[([a-zA-Z0-9_\-]+)\]", text))
    tool_evidence = _tool_evidence(state)
    citable = _citable_docs(state)
    # 分母只由"该引几条"和"有没有工具事实"构成。
    # 不能用 len(docs) 兜底：citable 为空恰恰是"没有一条该引"的信号，
    # 兜底成 5 会把一句完全正确、只靠工具事实支撑的答案判成 0.333。
    denom = min(MAX_CITE_DOCS, len(citable)) + tool_evidence
    coverage = min(1.0, (len(cites) + tool_evidence) / denom) if denom else 0.0

    # 这两个因子曾写死为 1.0（合计权重 0.30），等于所有答案白送 0.30 分，
    # 让 0.75 的阈值实际只在衡量 0.45 的真实证据 —— 召回完全错误也能过闸门。
    query = state.get("normalized") or state.get("raw_input") or ""
    agreement = _retrieval_agreement(query, docs, extra=state.get("retrieval_extra") or "")
    grounding = _self_consistency(state, text, cites)

    parts = {
        "rerank_top1": round(top1, 4),
        "citation_coverage": round(coverage, 4),
        "self_consistency": round(grounding, 4),
        "retrieval_agreement": round(agreement, 4),
        "risk_penalty": config.RISK_PENALTY.get(risk, 0.0),
    }
    confidence = (
        config.CONFIDENCE_WEIGHTS["rerank_top1"] * parts["rerank_top1"]
        + config.CONFIDENCE_WEIGHTS["citation_coverage"] * parts["citation_coverage"]
        + config.CONFIDENCE_WEIGHTS["self_consistency"] * parts["self_consistency"]
        + config.CONFIDENCE_WEIGHTS["retrieval_agreement"] * parts["retrieval_agreement"]
        + config.CONFIDENCE_WEIGHTS["risk"] * (1 - parts["risk_penalty"])
    )
    parts["total"] = round(confidence, 4)

    # 硬规则：命中即 block，不参与打分
    hard_block = None
    if MONEY_PROMISE_RE.search(text):
        hard_block = "answer_contains_money_promise"
    elif TIME_PROMISE_RE.search(text):
        hard_block = "answer_contains_time_promise"
    elif risk in ("L0", "L1") and docs and not cites and not tool_evidence:
        # 这条规则防的是"无据可依地讲政策"。
        # 但「已签收 8 天，超出 7 天窗口」这类答案是工具查出来的，
        # 本来就没有对应的政策可引 —— 有工具事实时不该算无引用。
        hard_block = "answer_without_citation"

    if hard_block:
        decision = "block"
    else:
        # 阈值按分数尺度选：开了 cross-encoder 时 rerank_score 是 sigmoid(logit)，
        # 分布和启发式那一套不同，用同一组阈值会系统性偏严（§41）。
        scale = config.GATE_THRESHOLD
        if docs and docs[0].get("cross_score") is not None:
            scale = config.GATE_THRESHOLD_CROSS
        if confidence < scale.get(risk, 0.65):
            decision = "low"
        else:
            decision = "pass"

    return {
        "confidence": parts["total"],
        "confidence_parts": parts,
        "gate_decision": decision,
        "handoff_reason": hard_block or ("low_confidence" if decision == "low" else None),
    }


def handoff(state: State) -> dict:
    reason = state.get("handoff_reason") or "unspecified"
    order = state.get("order_ctx") or {}

    priority = "P0" if state.get("risk_level") == "L3" else ("P1" if state.get("risk_level") == "L2" else "P2")
    result = call_tool("handoff_to_human", {
        "reason": reason[:100],
        "summary": f"用户问题：{(state.get('normalized') or '')[:120]}；触发原因：{reason}"[:200],
        "priority": priority,
        "order_no": order.get("order_no"),
    })

    ticket_id = result["result"]["ticket_id"] if result.get("ok") else None
    sla = result["result"].get("sla_minutes") if result.get("ok") else None

    # 被闸门拦下的草稿进入审核队列，人工改完再回流知识库
    if state.get("draft_answer") and reason != "identity_required":
        try:
            db.execute(
                """INSERT INTO review_queue
                   (session_id, query, draft_answer, citations, confidence, risk_level, reason, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)""",
                (
                    state.get("session_id", ""),
                    state.get("normalized", ""),
                    state.get("draft_answer", ""),
                    json.dumps(state.get("citations") or [], ensure_ascii=False),
                    float(state.get("confidence") or 0.0),
                    state.get("risk_level", "L0"),
                    reason,
                    dt.date.today().isoformat(),
                ),
            )
        except Exception:  # noqa: BLE001 - 审核队列落库失败不能阻断转人工
            pass

    fixed_answers = {
        "疑似查询他人订单信息": "抱歉，出于隐私保护，我不能查询或透露他人订单的信息。请让下单本人联系我们，或登录账号后自助查询。",
        "引导脱离平台交易": "抱歉，为保障您的资金和售后权益，交易需要在平台内完成。私下转账无法享受平台保障，也请不要添加个人微信。",
        "安全事件，立即升级人工": "您反馈的是安全问题，我们已经加急转接人工专员，请保持电话畅通；如涉及人身伤害，请先就医并保留凭证。",
    }

    if reason == "identity_required":
        answer = state.get("final_answer") or "需要先核对身份才能继续。"
    elif reason in fixed_answers:
        answer = fixed_answers[reason]
        if ticket_id:
            answer += f"（工单号 {ticket_id}）"
    else:
        answer = "这个问题需要人工同事为您处理，我已经登记并转接。"
        if ticket_id:
            answer += f"工单号 {ticket_id}"
            if sla:
                answer += f"，预计 {sla} 分钟内联系您。"
            else:
                answer += "。"

    return {
        "ticket_id": ticket_id,
        "final_answer": answer,
        "gate_decision": "block",
        "confidence": 0.0,
        "confidence_parts": state.get("confidence_parts", {}),
    }


def respond(state: State) -> dict:
    return {"final_answer": state.get("draft_answer", "")}
