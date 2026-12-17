"""纯 numpy 的 LSA 向量检索（TF-IDF → SVD，离线可复现）。"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .index import tokenize

_DIM = 64

class VectorIndex:
    def __init__(self, chunks: list[dict], dim: int = _DIM):
        self.chunks = chunks
        self.dim = dim
        self._build([tokenize(c.get("text", "")) for c in chunks])

    def _build(self, tokens_list: list[list[str]]) -> None:
        vocab = sorted({t for ts in tokens_list for t in ts})
        self.vocab = {t: i for i, t in enumerate(vocab)}
        n, v = len(tokens_list), len(vocab)
        if n == 0 or v == 0:
            self.Vt = self.doc_vecs = None
            return

        df = np.zeros(v, dtype=np.float32)
        for ts in tokens_list:
            for t in set(ts):
                df[self.vocab[t]] += 1
        self.idf = (np.log((1.0 + n) / (1.0 + df)) + 1.0).astype(np.float32)

        X = np.zeros((n, v), dtype=np.float32)
        for i, ts in enumerate(tokens_list):
            for t in ts:
                X[i, self.vocab[t]] += 1.0
        X = np.log1p(X) * self.idf

        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        X /= norms

        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        self.Vt = Vt[: min(self.dim, Vt.shape[0])].astype(np.float32)
        self.doc_vecs = self._normalize(X @ self.Vt.T)

    @staticmethod
    def _normalize(m: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(m, axis=-1, keepdims=True)
        norms[norms == 0] = 1.0
        return m / norms

    def encode(self, text: str) -> np.ndarray | None:
        if self.Vt is None:
            return None
        counts = Counter(t for t in tokenize(text) if t in self.vocab)
        if not counts:
            return None
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        for t, c in counts.items():
            vec[self.vocab[t]] = 1.0 + math.log(c)
        vec *= self.idf
        norm = float(np.linalg.norm(vec))
        if norm == 0:
            return None
        vec /= norm
        return self._normalize((vec @ self.Vt.T).reshape(1, -1))[0]

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        q = self.encode(query)
        if q is None or self.doc_vecs is None:
            return []
        sims = self.doc_vecs @ q
        out: list[dict] = []
        for i in np.argsort(-sims)[:top_k]:
            score = float(sims[i])
            if score <= 0:
                continue
            chunk = self.chunks[int(i)]
            out.append({
                "chunk_id": chunk["chunk_id"],
                "doc_type": chunk.get("doc_type"),
                "title": chunk.get("title", ""),
                "text": chunk.get("text", ""),
                "metadata": chunk.get("metadata", {}),
                "vector_score": round(score, 4),
            })
        return out

_VECTOR: "VectorIndex | None" = None

def get_vector_index() -> VectorIndex:
    global _VECTOR
    if _VECTOR is None:
        from .index import get_index

        _VECTOR = VectorIndex(get_index().chunks)
    return _VECTOR

def reset_vector_index() -> None:
    global _VECTOR
    _VECTOR = None
