"""bge-reranker cross-encoder（ONNX）；缺模型时自动回落启发式重排。"""
from __future__ import annotations

import math
from pathlib import Path
from .. import config

_PAD_ID = 1  # XLM-RoBERTa pad id
_SESSION = _TOKENIZER = None
_TRIED = False

def _model_path() -> Path | None:
    base = Path(config.RERANKER_MODEL_DIR)
    return next((c for n in ("model_int8.onnx", "model.onnx", "model_quantized.onnx")
                 for c in (base / "onnx" / n, base / n) if c.exists()), None)

def available() -> bool:
    if not config.ENABLE_RERANKER:
        return False
    if _SESSION is not None:
        return True
    try:
        import onnxruntime, tokenizers  # noqa: F401
    except ImportError:
        return False
    return _model_path() is not None

def _load() -> bool:
    global _SESSION, _TOKENIZER, _TRIED
    if _SESSION is not None or _TRIED:
        return _SESSION is not None
    _TRIED = True
    path, tok_path = _model_path(), Path(config.RERANKER_MODEL_DIR) / "tokenizer.json"
    if not path or not tok_path.exists():
        return False
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tok_path))
        tok.enable_truncation(max_length=config.RERANKER_MAX_LENGTH)
        tok.enable_padding(pad_id=_PAD_ID, pad_token="<pad>")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = config.RERANKER_THREADS
        _SESSION = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        _TOKENIZER = tok
        return True
    except Exception:
        _SESSION = None
        return False

def score(query: str, passages: list[str]) -> list[float] | None:
    if not passages:
        return []
    if not _load():
        return None
    try:
        import numpy as np
        encs = _TOKENIZER.encode_batch([(query, p or "") for p in passages])
        logits = _SESSION.run(None, {"input_ids": np.array([e.ids for e in encs], dtype=np.int64),
                                     "attention_mask": np.array([e.attention_mask for e in encs], dtype=np.int64)})[0]
        return [1.0 / (1.0 + math.exp(-float(x))) for x in logits.reshape(-1)]
    except Exception:
        return None

def reset() -> None:
    global _SESSION, _TOKENIZER, _TRIED
    _SESSION = _TOKENIZER = None
    _TRIED = False
