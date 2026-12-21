"""BM25 索引。"""
from __future__ import annotations

import json
from pathlib import Path
import jieba
from rank_bm25 import BM25Okapi
from .. import config

_INDEX: BM25Index | None = None
SINGLE_CHAR_CONTENT = frozenset("退换修价尺色重码洗穿磨破漏脏旧新寄送收发付扣补赔拆封试用买卖")

def tokenize(text: str, *, expand: bool = True) -> list[str]:
    toks = [t for t in jieba.lcut_for_search(text.lower()) if t.strip()]
    return toks + [ch for t in toks if len(t) >= 2 for ch in t if ch in SINGLE_CHAR_CONTENT] if expand else toks

def hit_dict(chunk: dict, **extra) -> dict:
    return {"chunk_id": chunk["chunk_id"], "doc_type": chunk.get("doc_type"), "title": chunk.get("title", ""),
            "text": chunk.get("text", ""), "metadata": chunk.get("metadata", {}), **extra}

class BM25Index:
    def __init__(self, chunks: list[dict]):
        self.chunks, self._by_id = chunks, {c["chunk_id"]: c for c in chunks}
        self._tokens = [tokenize(c.get("text", "")) for c in chunks]
        self._bm25 = BM25Okapi(self._tokens) if self._tokens else None

    @classmethod
    def load(cls, path: str | Path | None = None) -> BM25Index:
        if not (p := Path(path or config.CHUNK_FILE)).exists():
            raise FileNotFoundError(f"{p} 不存在，请先运行: python -m app.ingestion.chunk")
        return cls([json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()])

    def vocab(self) -> set[str]: return {t for ts in self._tokens for t in ts}

    def search(self, query: str, top_k: int = 20, doc_types: list[str] | None = None) -> list[dict]:
        if not self._bm25:
            return []
        scores, out = self._bm25.get_scores(tokenize(query)), []
        for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
            if scores[i] <= 1e-6:
                break
            if not doc_types or self.chunks[i].get("doc_type") in doc_types:
                out.append(hit_dict(self.chunks[i], bm25_score=float(scores[i])))
                if len(out) >= top_k:
                    break
        return out

def get_chunk(chunk_id: str) -> dict | None:
    return dict(c) if (c := get_index()._by_id.get(chunk_id)) else None

def get_index() -> BM25Index:
    global _INDEX
    if _INDEX is None:
        _INDEX = BM25Index.load()
    return _INDEX

def reset_index() -> None:
    global _INDEX
    _INDEX = None
