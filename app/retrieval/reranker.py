"""bge-reranker cross-encoder（ONNX）。可选依赖，缺模型时自动回落启发式重排。"""
from __future__ import annotations

import math
from pathlib import Path

from .. import config

_PAD_ID = 1  # XLM-RoBERTa 的 pad id 是 1
_SESSION = None
_TOKENIZER = None
_TRIED = False

def _model_path() -> Path | None:
    """优先 int8，其次 fp32。"""
    base = Path(config.RERANKER_MODEL_DIR)
    for name in ("model_int8.onnx", "model.onnx", "model_quantized.onnx"):
        for candidate in (base / "onnx" / name, base / name):
            if candidate.exists():
                return candidate
    return None

def available() -> bool:
    if not config.ENABLE_RERANKER:
        return False
    if _SESSION is not None:
        return True
    try:
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
    except ImportError:
        return False
    return _model_path() is not None

def _load() -> bool:
    global _SESSION, _TOKENIZER, _TRIED
    if _SESSION is not None:
        return True
    if _TRIED:
        return False
    _TRIED = True

    path = _model_path()
    tok_path = Path(config.RERANKER_MODEL_DIR) / "tokenizer.json"
    if path is None or not tok_path.exists():
        return False

    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_path))
        tok.enable_truncation(max_length=config.RERANKER_MAX_LENGTH)
        tok.enable_padding(pad_id=_PAD_ID, pad_token="<pad>")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = config.RERANKER_THREADS
        _SESSION = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        _TOKENIZER = tok
        return True
    except Exception:
        _SESSION = None
        return False

def score(query: str, passages: list[str]) -> list[float] | None:
    """返回每条 passage 的 sigmoid 相关性（0~1）；失败返回 None，不抛异常。"""
    if not passages:
        return []
    if not _load() or _SESSION is None or _TOKENIZER is None:
        return None

    try:
        import numpy as np

        encs = _TOKENIZER.encode_batch([(query, p or "") for p in passages])
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        logits = _SESSION.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        return [1.0 / (1.0 + math.exp(-float(x))) for x in logits.reshape(-1)]
    except Exception:
        return None

def reset() -> None:
    global _SESSION, _TOKENIZER, _TRIED
    _SESSION = _TOKENIZER = None
    _TRIED = False
