"""BM25 索引。初版只做关键词检索，向量检索留了接口，见 pipeline.py。"""
from __future__ import annotations

import json
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

from .. import config

_INDEX: "BM25Index | None" = None


def tokenize(text: str) -> list[str]:
    return [t for t in jieba.lcut_for_search(text.lower()) if t.strip()]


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
