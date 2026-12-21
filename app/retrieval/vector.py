"""纯 numpy 的 LSA 向量检索（TF-IDF → SVD，离线可复现）。"""
from __future__ import annotations

import math
from collections import Counter
import numpy as np
from .index import hit_dict, tokenize

_DIM, _VECTOR = 64, None

class VectorIndex:
    def __init__(self, chunks: list[dict], dim: int = _DIM):
        self.chunks, self.dim = chunks, dim
        self._build([tokenize(c.get("text", "")) for c in chunks])

    def _build(self, tokens_list: list[list[str]]) -> None:
        vocab = sorted({t for ts in tokens_list for t in ts})
        self.vocab, n, v = {t: i for i, t in enumerate(vocab)}, len(tokens_list), len(vocab)
        if not n or not v:
            self.Vt = self.doc_vecs = None
            return
        df, X = np.zeros(v, dtype=np.float32), np.zeros((n, v), dtype=np.float32)
        for i, ts in enumerate(tokens_list):
            for t in set(ts):
                df[self.vocab[t]] += 1
            for t in ts:
                X[i, self.vocab[t]] += 1.0
        self.idf = (np.log((1.0 + n) / (1.0 + df)) + 1.0).astype(np.float32)
        X = self._normalize(np.log1p(X) * self.idf)
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        self.Vt = Vt[: min(self.dim, Vt.shape[0])].astype(np.float32)
        self.doc_vecs = self._normalize(X @ self.Vt.T)

    @staticmethod
    def _normalize(m: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(m, axis=-1, keepdims=True)
        norms[norms == 0] = 1.0
        return m / norms

    def encode(self, text: str) -> np.ndarray | None:
        if self.Vt is None or not (counts := Counter(t for t in tokenize(text) if t in self.vocab)):
            return None
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        for t, c in counts.items():
            vec[self.vocab[t]] = 1.0 + math.log(c)
        vec *= self.idf
        norm = float(np.linalg.norm(vec))
        return self._normalize(((vec / norm) @ self.Vt.T).reshape(1, -1))[0] if norm else None

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        if self.doc_vecs is None or (q := self.encode(query)) is None:
            return []
        sims = self.doc_vecs @ q
        return [hit_dict(self.chunks[int(i)], vector_score=round(float(sims[i]), 4))
                for i in np.argsort(-sims)[:top_k] if sims[i] > 0]

def get_vector_index() -> VectorIndex:
    global _VECTOR
    if _VECTOR is None:
        from .index import get_index
        _VECTOR = VectorIndex(get_index().chunks)
    return _VECTOR

def reset_vector_index() -> None:
    global _VECTOR
    _VECTOR = None
