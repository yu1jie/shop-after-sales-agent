"""混合检索：BM25 + 向量 RRF 融合 → 启发式 / cross-encoder 重排。"""
from __future__ import annotations

import re
from .. import config
from ..schemas import INTENT_DOC_FILTER
from .index import SINGLE_CHAR_CONTENT, get_index, tokenize
from .lexicon import KNOWN_VARIANTS

STOPWORDS = {
    "你们", "我们", "你", "我", "的", "了", "吗", "呢", "啊", "吧", "怎么", "什么", "支持", "可以",
    "能否", "请问", "一下", "这个", "那个", "是", "有", "在", "还", "和", "就", "都", "也",
    "咋", "啥", "呗", "嘛", "啦", "咯", "哟", "喔", "咋样", "咋办", "咋整", "怎么办", "怎么样",
    "之内", "之后", "之前", "一直", "那天", "还是", "或者", "而且", "是从", "时候", "回来", "回去",
    "退回去", "自己", "没人", "没人管", "能发", "能开", "能改", "可以吗", "行不行", "是不是",
    "哪里", "哪些", "地方", "不动", "证件", "东西", "注意", "保证", "一定", "明天", "今天", "后天",
    "个点", "多点", "多少", "能补", "送到", "易点", "便易",
}
_NUMERAL_CHARS, _NUMERAL_SUFFIX = set("零一二三四五六七八九十百千万两几"), ("小时", "天", "日", "个", "号", "月", "年", "次")
META_TERMS = {"订单", "订单号", "单号", "尾号", "手机号", "号码", "姓名", "地址", "备注", "客服", "人工", "系统", "页面", "查询", "留言"}
_IDENTIFIER_RE = re.compile(r"^(?:so\d{6,}|[a-z]{2,}[_-]?\d{3,}|\d{3,})$", re.I)
OOV_RATIO_THRESHOLD = 0.4

def _is_numeral_like(token: str) -> bool:
    for s in _NUMERAL_SUFFIX:
        if token.endswith(s) and len(token) > len(s):
            token = token[:-len(s)]
            break
    return bool(token) and (token.isdigit() or all(ch in _NUMERAL_CHARS for ch in token))

def content_terms(text: str, *, expand: bool = True) -> list[str]:
    """有信息量的实词（去重保序）；expand=False 用于 OOV，避免单字展开稀释生词。"""
    return list(dict.fromkeys(t for t in tokenize(text, expand=expand) if t not in STOPWORDS and (len(t) >= 2 or t in SINGLE_CHAR_CONTENT)))

def is_identifier(token: str) -> bool: return bool(_IDENTIFIER_RE.match(token))
def saturate(x: float, k: float = 3.0) -> float: return x / (x + k) if x > 0 else 0.0

def oov_terms(query: str) -> list[str]:
    vocab = get_index().vocab()
    return [t for t in content_terms(query, expand=False)
            if not is_identifier(t) and t not in META_TERMS and not _is_numeral_like(t) and t not in KNOWN_VARIANTS and t not in vocab]

def oov_ratio(query: str) -> float:
    terms = [t for t in content_terms(query, expand=False) if not is_identifier(t)]
    return len(oov_terms(query)) / len(terms) if terms else 0.0

def is_out_of_scope(query: str) -> bool: return oov_ratio(query) > OOV_RATIO_THRESHOLD

def _rrf_fuse(rankings: list[list[dict]], k: int | None = None) -> list[dict]:
    k, score, pool = k or config.RRF_K, {}, {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            cid = doc["chunk_id"]
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank)
            pool[cid] = {**doc, **pool[cid]} if cid in pool else dict(doc)
    return [{**pool[cid], "rrf_score": s} for cid, s in sorted(score.items(), key=lambda kv: kv[1], reverse=True)]

def hybrid_search(query: str, top_k: int | None = None, intent: str | None = None) -> list[dict]:
    if is_out_of_scope(query):
        return []
    top_k, doc_types = top_k or config.TOP_K_RETRIEVE, INTENT_DOC_FILTER.get(intent or "", None)
    bm25_hits = get_index().search(query, top_k=top_k, doc_types=doc_types)
    if not config.ENABLE_VECTOR:
        return bm25_hits
    from .vector import get_vector_index
    vec_hits = get_vector_index().search(query, top_k=top_k)
    vec_hits = [d for d in vec_hits if d.get("doc_type") in doc_types] if doc_types else vec_hits
    return _rrf_fuse([bm25_hits, vec_hits]) if vec_hits else bm25_hits

def rerank(query: str, docs: list[dict], top_k: int | None = None, *, use_cross: bool = True) -> list[dict]:
    top_k, base = top_k or config.TOP_K_RERANK, content_terms(query)
    terms = {t for t in base if not is_identifier(t)} or set(base) or set(query)
    scored = []
    for doc in docs:
        cov = sum(t in doc.get("text", "") for t in terms) / max(len(terms), 1)
        final = (0.6 * max(saturate(doc.get("bm25_score", 0.0)), doc.get("vector_score", 0.0)) + 0.4 * cov) * (0.3 if cov == 0.0 else 1.0)
        scored.append({**doc, "rerank_score": round(final, 4), "term_coverage": round(cov, 4)})
    if not scored:
        return []
    scored.sort(key=lambda d: d["rerank_score"], reverse=True)
    if use_cross and config.ENABLE_RERANKER:
        from . import reranker
        if reranker.available() and (cross := reranker.score(query, [d.get("text", "") for d in scored])) and len(cross) == len(scored):
            for d, s in zip(scored, cross):
                cs = round(float(s), 4)
                d.update(heuristic_score=d["rerank_score"], cross_score=cs, rerank_score=cs)
            return sorted(scored, key=lambda d: d["cross_score"], reverse=True)[:top_k]
    cutoff = max(0.25, scored[0]["rerank_score"] * 0.6)
    return [d for d in scored if d["rerank_score"] >= cutoff][:top_k]

def retrieve_and_rerank(query: str, intent: str | None = None) -> list[dict]:
    return rerank(query, hybrid_search(query, intent=intent))
