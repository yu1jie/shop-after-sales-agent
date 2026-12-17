"""混合检索：BM25 + 向量 RRF 融合 → 启发式 / cross-encoder 重排。"""
from __future__ import annotations

import re

from .. import config
from ..schemas import INTENT_DOC_FILTER
from .index import SINGLE_CHAR_CONTENT, get_index, tokenize
from .lexicon import KNOWN_VARIANTS

STOPWORDS = {
    "你们", "我们", "你", "我", "的", "了", "吗", "呢", "啊", "吧",
    "怎么", "什么", "支持", "可以", "能否", "请问", "一下", "这个",
    "那个", "是", "有", "在", "还", "和", "就", "都", "也",
    "咋", "啥", "呗", "嘛", "啦", "咯", "哟", "喔", "咋样", "咋办", "咋整", "怎么办", "怎么样",
    "之内", "之后", "之前", "一直", "那天", "还是", "或者", "而且",
    "是从", "时候", "回来", "回去", "退回去", "自己", "没人", "没人管",
    "能发", "能开", "能改", "可以吗", "行不行", "是不是",
    "哪里", "哪些", "地方", "不动", "证件",
    "东西", "注意", "保证", "一定", "明天", "今天", "后天", "个点", "多点",
    "多少", "能补", "送到", "易点", "便易",
}

_NUMERAL_CHARS = set("零一二三四五六七八九十百千万两几")
_NUMERAL_SUFFIX = ("小时", "天", "日", "个", "号", "月", "年", "次")
META_TERMS = {"订单", "订单号", "单号", "尾号", "手机号", "号码", "姓名", "地址",
              "备注", "客服", "人工", "系统", "页面", "查询", "留言"}
_IDENTIFIER_RE = re.compile(r"^(?:so\d{6,}|[a-z]{2,}[_-]?\d{3,}|\d{3,})$", re.I)
OOV_RATIO_THRESHOLD = 0.4

def _is_numeral_like(token: str) -> bool:
    t = token
    for suffix in _NUMERAL_SUFFIX:
        if t.endswith(suffix) and len(t) > len(suffix):
            t = t[:-len(suffix)]
            break
    return bool(t) and (t.isdigit() or all(ch in _NUMERAL_CHARS for ch in t))

def content_terms(text: str, *, expand: bool = True) -> list[str]:
    """有信息量的实词（去重保序）。expand=False 用于 OOV 判断，避免单字展开稀释生词。"""
    out: list[str] = []
    seen: set[str] = set()
    for t in tokenize(text, expand=expand):
        if t in seen or t in STOPWORDS or (len(t) < 2 and t not in SINGLE_CHAR_CONTENT):
            continue
        seen.add(t)
        out.append(t)
    return out

def is_identifier(token: str) -> bool:
    return bool(_IDENTIFIER_RE.match(token))

def oov_terms(query: str) -> list[str]:
    """知识库外的实词：剔除标识符、元话语词、数词、词典已知说法。"""
    vocab = get_index().vocab()
    return [
        t for t in content_terms(query, expand=False)
        if not is_identifier(t)
        and t not in META_TERMS
        and not _is_numeral_like(t)
        and t not in KNOWN_VARIANTS
        and t not in vocab
    ]

def oov_ratio(query: str) -> float:
    terms = [t for t in content_terms(query, expand=False) if not is_identifier(t)]
    return len(oov_terms(query)) / len(terms) if terms else 0.0

def is_out_of_scope(query: str) -> bool:
    return oov_ratio(query) > OOV_RATIO_THRESHOLD

def _vector_search(query: str, top_k: int) -> list[dict]:
    if not config.ENABLE_VECTOR:
        return []
    from .vector import get_vector_index

    return get_vector_index().search(query, top_k=top_k)

def _rrf_fuse(rankings: list[list[dict]], k: int | None = None) -> list[dict]:
    """RRF 融合；同一 chunk 多路命中时合并字段。"""
    k = k or config.RRF_K
    score: dict[str, float] = {}
    pool: dict[str, dict] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            cid = doc["chunk_id"]
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank)
            if cid in pool:
                for key, val in doc.items():
                    pool[cid].setdefault(key, val)
            else:
                pool[cid] = dict(doc)
    return [
        {**pool[cid], "rrf_score": s}
        for cid, s in sorted(score.items(), key=lambda kv: kv[1], reverse=True)
    ]

def saturate(x: float, k: float = 3.0) -> float:
    """把无上界的 BM25 分数压到 0~1。"""
    return x / (x + k) if x > 0 else 0.0

def hybrid_search(query: str, top_k: int | None = None, intent: str | None = None) -> list[dict]:
    top_k = top_k or config.TOP_K_RETRIEVE
    doc_types = INTENT_DOC_FILTER.get(intent or "", None)
    if is_out_of_scope(query):
        return []

    bm25_hits = get_index().search(query, top_k=top_k, doc_types=doc_types)
    vector_hits = _vector_search(query, top_k=top_k)
    if doc_types:
        vector_hits = [d for d in vector_hits if d.get("doc_type") in doc_types]
    return _rrf_fuse([bm25_hits, vector_hits]) if vector_hits else bm25_hits

def rerank(query: str, docs: list[dict], top_k: int | None = None, *, use_cross: bool = True) -> list[dict]:
    top_k = top_k or config.TOP_K_RERANK
    base_terms = content_terms(query)
    terms = {t for t in base_terms if not is_identifier(t)} or set(base_terms) or set(query)

    scored = []
    for doc in docs:
        text = doc.get("text", "")
        coverage = len({t for t in terms if t in text}) / max(len(terms), 1)
        lexical = max(saturate(doc.get("bm25_score", 0.0)), doc.get("vector_score", 0.0))
        final = 0.6 * lexical + 0.4 * coverage
        if coverage == 0.0:
            final *= 0.3
        scored.append({**doc, "rerank_score": round(final, 4), "term_coverage": round(coverage, 4)})

    scored.sort(key=lambda d: d["rerank_score"], reverse=True)
    if not scored:
        return []

    if use_cross and config.ENABLE_RERANKER:
        from . import reranker

        if reranker.available():
            cross = reranker.score(query, [d.get("text", "") for d in scored])
            if cross and len(cross) == len(scored):
                # rerank_score 统一换成 cross 分，闸门与 agreement 都读这一个字段
                for d, s in zip(scored, cross):
                    d["cross_score"] = round(float(s), 4)
                    d["heuristic_score"] = d["rerank_score"]
                scored.sort(key=lambda d: d["cross_score"], reverse=True)
                for d in scored:
                    d["rerank_score"] = d["cross_score"]
                return scored[:top_k]

    # 只做排序截断，淘汰交给 OOV 与置信度闸门
    cutoff = max(0.25, scored[0]["rerank_score"] * 0.6)
    return [d for d in scored if d["rerank_score"] >= cutoff][:top_k]

def retrieve_and_rerank(query: str, intent: str | None = None) -> list[dict]:
    return rerank(query, hybrid_search(query, intent=intent))
