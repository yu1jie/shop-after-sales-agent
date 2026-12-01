"""BM25 索引。初版只做关键词检索，向量检索留了接口，见 pipeline.py。"""
from __future__ import annotations

import json
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

from .. import config

_INDEX: "BM25Index | None" = None


# 中文单字实词：jieba 会把「退换」当成一个完整词，
# 而用户问「还能退吗」切出来的是单字「退」—— 两边在 BM25 里对不上，
# 于是最该被召回的那条政策文档直接掉出候选。
# 对白名单里的单字做一次展开，让「退换」同时贡献 token「退」「换」。
# 只展开实词，虚词（的/了/吗）不进白名单，噪声可控。
SINGLE_CHAR_CONTENT = frozenset(
    "退换修价尺色重码洗穿磨破漏脏旧新寄送收发付扣补赔拆封试用买卖"
)


def tokenize(text: str, *, expand: bool = True) -> list[str]:
    """分词。expand 控制是否做单字实词展开。

    展开对**检索**是必要的（见上面的注释），但对**判断知识库有没有覆盖**
    是有害的：把「货到付款」拆出「付」，而「付」在词表里是高频字，
    于是「知识库里没有货到付款」这个事实被稀释成 OOV 0.25，闸门就放行了。
    所以 OOV 侧一律 expand=False。
    """
    toks = [t for t in jieba.lcut_for_search(text.lower()) if t.strip()]
    if not expand:
        return toks
    extra = [ch for t in toks if len(t) >= 2 for ch in t if ch in SINGLE_CHAR_CONTENT]
    return toks + extra


class BM25Index:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self._tokens = [tokenize(c.get("text", "")) for c in chunks]
        self._bm25 = BM25Okapi(self._tokens) if self._tokens else None

    @classmethod
    def load(cls, path: str | Path | None = None) -> "BM25Index":
        p = Path(path or config.CHUNK_FILE)
        if not p.exists():
            raise FileNotFoundError(
                f"{p} 不存在，请先运行: python -m app.ingestion.chunk"
            )
        chunks = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        return cls(chunks)

    def vocab(self) -> set[str]:
        return {t for tokens in self._tokens for t in tokens}

    def search(
        self,
        query: str,
        top_k: int = 20,
        doc_types: list[str] | None = None,
    ) -> list[dict]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results: list[dict] = []
        for i in order:
            if scores[i] <= 1e-6:
                break  # 排序后一旦跌到 0 分，后面的全是无关块
            chunk = self.chunks[i]
            if doc_types and chunk.get("doc_type") not in doc_types:
                continue
            results.append({
                "chunk_id": chunk["chunk_id"],
                "doc_type": chunk.get("doc_type"),
                "title": chunk.get("title", ""),
                "text": chunk.get("text", ""),
                "metadata": chunk.get("metadata", {}),
                "bm25_score": float(scores[i]),
            })
            if len(results) >= top_k:
                break
        return results


def get_chunk(chunk_id: str) -> dict | None:
    """按 chunk_id 精确取块，用于 SKU 这类强标识符的直达检索。"""
    for chunk in get_index().chunks:
        if chunk["chunk_id"] == chunk_id:
            return dict(chunk)
    return None


def get_index() -> BM25Index:
    global _INDEX
    if _INDEX is None:
        _INDEX = BM25Index.load()
    return _INDEX


def reset_index() -> None:
    """换了 chunks.jsonl 之后调用，避免进程内缓存不刷新。"""
    global _INDEX
    _INDEX = None
