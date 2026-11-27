"""混合检索 + 重排。

初版：
    BM25（已实现） + 向量（接口预留，未配 embedding 时降级） → RRF → 启发式重排。
    接 bge-reranker 只需替换 rerank()，上游接口不变。
"""
from __future__ import annotations

from .. import config
from ..schemas import INTENT_DOC_FILTER
from .index import get_index, tokenize

# 停用词：这些词命中不代表「有答案」，反而最容易造成假召回
STOPWORDS = {
    "你们", "我们", "你", "我", "的", "了", "吗", "呢", "啊", "吧",
    "怎么", "什么", "支持", "可以", "能否", "请问", "一下", "这个",
    "那个", "是", "有", "在", "还", "和", "就", "都", "也",
}


def content_terms(text: str) -> list[str]:
    """只保留有信息量的词，用于覆盖率与 OOV 判断。"""
    return [t for t in tokenize(text) if len(t) >= 2 and t not in STOPWORDS]


def oov_ratio(query: str) -> float:
    """查询里有多少实词是知识库从未出现过的。

    这是「无答案」最便宜的检测手段：用户问的东西库里压根没有，
    再高的 BM25 分也是巧合匹配。
    """
    terms = content_terms(query)
    if not terms:
        return 0.0
    vocab = get_index().vocab()
    return sum(1 for t in terms if t not in vocab) / len(terms)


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
    if oov_ratio(query) > 0.4:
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
    terms = set(content_terms(query)) or set(query)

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
