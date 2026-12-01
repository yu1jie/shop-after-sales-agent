"""混合检索 + 重排。

初版：
    BM25（已实现） + 向量（接口预留，未配 embedding 时降级） → RRF → 启发式重排。
    接 bge-reranker 只需替换 rerank()，上游接口不变。
"""
from __future__ import annotations

import re

from .. import config
from ..schemas import INTENT_DOC_FILTER
from .index import SINGLE_CHAR_CONTENT, get_index, tokenize

# 停用词：这些词命中不代表「有答案」，反而最容易造成假召回
STOPWORDS = {
    "你们", "我们", "你", "我", "的", "了", "吗", "呢", "啊", "吧",
    "怎么", "什么", "支持", "可以", "能否", "请问", "一下", "这个",
    "那个", "是", "有", "在", "还", "和", "就", "都", "也",
}

# 元话语词：属于「怎么问」的组成部分（身份核验、单据指代），
# 不是「问什么」的业务内容，知识库里本来就不该收录。
# 注意：它们只从 OOV 的**分子**里剔除，仍保留在分母中 —— 它们是正常词汇，
# 词表里有就不算 OOV，没有也仅仅是因为词表覆盖不足，不代表用户超纲。
META_TERMS = {
    "订单", "订单号", "单号", "尾号", "手机号", "号码", "姓名", "地址",
    "备注", "客服", "人工", "系统", "页面", "查询", "留言",
}

# 标识符：订单号 SO202611210041、SKU 编码、纯数字尾号。
# 这类串永远不会出现在知识库里 —— 它们属于「查数据」，不属于「查知识」，
# 参与 OOV 计算只会让分母失真。
_IDENTIFIER_RE = re.compile(r"^(?:so\d{6,}|[a-z]{2,}[_-]?\d{3,}|\d{3,})$", re.I)

# OOV 判定门槛
OOV_RATIO_THRESHOLD = 0.4


def content_terms(text: str, *, expand: bool = True) -> list[str]:
    """只保留有信息量的实词，用于覆盖率与 OOV 判断。

    expand=True（默认）：给检索/覆盖率用，单字实词展开 + 放行。
        展开后「付款」会同时产出「付」，这正是让「退换」匹配上「退」的机制。
    expand=False：给 OOV 判断用。
        展开会把一个生词拆成若干词表里的高频字，直接掩盖「知识库没有覆盖」
        这个事实 —— 详见 index.tokenize 的注释。

    同时去重：展开后「付款」和「货到付款」都会贡献「付」，
    重复项会让覆盖率的分母虚高、把 OOV 比例压低。
    """
    seen: set[str] = set()
    out: list[str] = []
    for t in tokenize(text, expand=expand):
        if t in seen or t in STOPWORDS:
            continue
        if len(t) < 2 and t not in SINGLE_CHAR_CONTENT:
            continue
        seen.add(t)
        out.append(t)
    return out


def is_identifier(token: str) -> bool:
    """订单号 / SKU 编码 / 纯数字尾号。"""
    return bool(_IDENTIFIER_RE.match(token))


def oov_terms(query: str) -> list[str]:
    """真正意义上的「知识库外实词」。

    连续剔除三层不属于「知识」的东西：
      1. 标识符（订单号、SKU 码、纯数字）—— 查数据，不是查知识
      2. 元话语词（尾号、订单号、客服…）—— 怎么问，不是问什么
      3. 词表里已有的词 —— 当然不算 OOV
    """
    vocab = get_index().vocab()
    return [
        t for t in content_terms(query, expand=False)
        if not is_identifier(t) and t not in META_TERMS and t not in vocab
    ]


def oov_ratio(query: str) -> float:
    """知识库外实词的占比。

    分母只剔除标识符，保留元话语词 —— 后者是正常语言成分，词表里有就自然
    拉低比例；分子额外豁免元话语词，因为它们缺失只反映词表覆盖，不反映超纲。

    为什么单纯一个比例不可靠：
        同一个问题「订单 SO... 签收 3 天了还能退吗？尾号 5513」只有 5 个实词，
        3 个 OOV 就占 60%；把主语补全成 8 个实词，同样的 3 个只占 37.5%。
        差别来自句子长度，与知识库覆盖度无关 —— 短句因此被系统性误杀。
    """
    terms = [t for t in content_terms(query, expand=False) if not is_identifier(t)]
    if not terms:
        return 0.0
    return len(oov_terms(query)) / len(terms)


def is_out_of_scope(query: str) -> bool:
    """是否判定为「知识库外」的提问。

    只看比例，不再叠加绝对数门槛。

    为什么试过又去掉：曾加过「OOV 词 >= 2 个才拦」，想避免单个口语替代词
    （「东西」指商品）被放大成超纲信号。实测代价太大 ——
    「你们支持货到付款吗」只有「货到付款」一个生词，「发票可以红冲吗」
    只有「红冲」一个，它们都是货真价值的超纲问题，却被这道门槛放行，
    无答案类的拒答正确率从 0.93 掉到 0.75。

    分母清理干净（剔除标识符、豁免元话语词）之后，比例本身就是可靠信号：
        「订单 SO… 签收 3 天了还能退吗？尾号 5513」→ 0/3 = 0.00   放行
        「你们支持货到付款吗」          → 1/1 = 1.00   拦截
        「有质量问题…这个能吃的东西还能退吗」→ 1/4 = 0.25   放行
    """
    return oov_ratio(query) > OOV_RATIO_THRESHOLD


def _vector_search(query: str, top_k: int) -> list[dict]:
    """向量检索。

    TODO(第 1 周补完):
        1. 调 embedding 接口拿 query 向量（bge-m3 / bge-large-zh-v1.5）
        2. 在 pgvector 里做 cosine 检索，返回 chunk_id + similarity
        3. 与 BM25 结果做 RRF 融合
    当前未配置 embedding 时直接返回空，链路自动降级为纯 BM25。
    """
    if not (config.EMBEDDING_API_KEY and config.EMBEDDING_MODEL):
        return []
    return []


def _rrf_fuse(rankings: list[list[dict]], k: int = None) -> list[dict]:
    """Reciprocal Rank Fusion：多路召回按名次融合，避免分数尺度不一致。"""
    k = k or config.RRF_K
    score: dict[str, float] = {}
    pool: dict[str, dict] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            cid = doc["chunk_id"]
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank)
            pool.setdefault(cid, doc)

    fused = []
    for cid, s in sorted(score.items(), key=lambda kv: kv[1], reverse=True):
        doc = dict(pool[cid])
        doc["rrf_score"] = s
        fused.append(doc)
    return fused


def saturate(x: float, k: float = 3.0) -> float:
    """把无上界的 BM25 分数压到 0~1，便于进入置信度公式。

    TODO: 换成 cross-encoder 的 logits 后做 sigmoid，才是真正可标定的分数。
    """
    return x / (x + k) if x > 0 else 0.0


def hybrid_search(query: str, top_k: int | None = None, intent: str | None = None) -> list[dict]:
    top_k = top_k or config.TOP_K_RETRIEVE
    doc_types = INTENT_DOC_FILTER.get(intent or "", None)

    # 实词大半不在词表里 → 判定为知识库外的提问，直接返回空
    if is_out_of_scope(query):
        return []

    bm25_hits = get_index().search(query, top_k=top_k, doc_types=doc_types)
    vector_hits = _vector_search(query, top_k=top_k)

    if vector_hits:
        return _rrf_fuse([bm25_hits, vector_hits])
    return bm25_hits


def rerank(query: str, docs: list[dict], top_k: int | None = None) -> list[dict]:
    """重排。

    TODO(第 1 周末替换): bge-reranker-v2-m3 交叉编码，返回 calibrated score。
    当前用「BM25 分数 + 查询词覆盖率」做近似，够跑通链路，不够写进简历数字。
    """
    top_k = top_k or config.TOP_K_RERANK
    # 标识符不参与覆盖率：文档里不可能出现订单号，把它算进分母只会让
    # 「带单号的问题」天然低分 —— 而它们恰恰是最需要被检索到的。
    base_terms = content_terms(query)
    terms = {t for t in base_terms if not is_identifier(t)} or set(base_terms) or set(query)

    scored = []
    for doc in docs:
        text = doc.get("text", "")
        hit_terms = {t for t in terms if t in text}
        coverage = len(hit_terms) / max(len(terms), 1)
        base = saturate(doc.get("bm25_score", 0.0))
        final = 0.6 * base + 0.4 * coverage
        if coverage == 0.0:
            final *= 0.3  # 实词一个都没命中，基本是巧合匹配

        d = dict(doc)
        d["rerank_score"] = round(final, 4)
        d["term_coverage"] = round(coverage, 4)
        scored.append(d)

    scored.sort(key=lambda d: d["rerank_score"], reverse=True)
    if not scored:
        return []

    # 相对 + 绝对双阈值：低于最高分 75%、或低于 0.40 的一律丢掉
    cutoff = max(0.40, scored[0]["rerank_score"] * 0.75)
    return [d for d in scored if d["rerank_score"] >= cutoff][:top_k]


def retrieve_and_rerank(query: str, intent: str | None = None) -> list[dict]:
    candidates = hybrid_search(query, intent=intent)
    return rerank(query, candidates)
