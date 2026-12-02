"""稠密向量检索。

为什么是 LSA 而不是 bge-m3：
    评测必须**离线可复现**（`run_eval` 强制关掉 LLM）。接一个 API embedding，
    每次评测的向量都可能不同，指标就不可比了；装 sentence-transformers + torch
    要拉 2G 依赖，还会把"换台机器能不能跑起来"重新变成一个问题。

    所以这一层用纯 numpy 做 TF-IDF → SVD 降维的 LSA 编码：
    把「词共现」压进低维空间，语义相近的文档在向量上靠近。
    它不是 bge 那种真语义模型，但对「开胶 / 脱线 / 破损」这类同簇词
    已经能把它们拉到一起。

    关键是**接口与真模型一致**：`encode()` 换掉、`Vt` 换成模型输出，其余不动。
    TODO(第 1 周): 换成 bge-m3 + pgvector，本文件只保留 encode/search 两个方法。
"""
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
        tokens_list = [tokenize(c.get("text", "")) for c in chunks]
        self._build(tokens_list)

    def _build(self, tokens_list: list[list[str]]) -> None:
        vocab = sorted({t for ts in tokens_list for t in ts})
        self.vocab = {t: i for i, t in enumerate(vocab)}
        n, v = len(tokens_list), len(vocab)
        if n == 0 or v == 0:
            self.Vt = None
            self.doc_vecs = None
            return

        df = np.zeros(v, dtype=np.float32)
        for ts in tokens_list:
            for t in set(ts):
                df[self.vocab[t]] += 1
        # 与 sklearn 的 smooth_idf 同口径，避免除零
        self.idf = (np.log((1.0 + n) / (1.0 + df)) + 1.0).astype(np.float32)

        X = np.zeros((n, v), dtype=np.float32)
        for i, ts in enumerate(tokens_list):
            for t in ts:
                X[i, self.vocab[t]] += 1.0
        X = np.log1p(X) * self.idf  # sublinear tf：出现 10 次不等于相关 10 倍

        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        X /= norms

        # full_matrices=False 让 68×V 的矩阵只算 min(68,V) 个奇异值，毫秒级
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        k = min(self.dim, Vt.shape[0])
        self.Vt = Vt[:k].astype(np.float32)      # (k, V)
        self.doc_vecs = self._normalize(X @ self.Vt.T)

    @staticmethod
    def _normalize(m: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(m, axis=-1, keepdims=True)
        norms[norms == 0] = 1.0
        return m / norms

    def encode(self, text: str) -> np.ndarray | None:
        """把 query 编成同空间的向量。全是词表外的词时返回 None。"""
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
        order = np.argsort(-sims)[:top_k]
        out: list[dict] = []
        for i in order:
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
