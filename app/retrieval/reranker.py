"""bge-reranker cross-encoder（ONNX 版）。

为什么要有这层：
    BM25 + 词典扩展在 top20 上能召回 0.964，但 top5 只有 0.764 —— 正确文档
    已经在候选池里，只是排不上去（§40）。排序问题不该用"加大召回"来解。
    实测让 LLM 从 top20 里挑 5 条能到 0.893（+11.4pt），但延迟 9 秒不能上线。
    cross-encoder 是同一件事的便宜版本：query 和 passage 拼在一起过一遍模型，
    直接输出相关性分数，CPU 上几十到几百毫秒。

设计约束：
    1. **可选依赖**：没装 onnxruntime / 没下模型时 available() 返回 False，
       调用方自动回落到原来的启发式重排。保证 clone 下来零下载也能跑。
    2. **可选降级**：int8 量化版 266MB 优先（CPU 快 2~3 倍），有 fp32 就用 fp32。
    3. **线程安全**：onnxruntime 的 InferenceSession.run() 本身可并发，
       所以模块级只保留一个 session，不锁。
"""
from __future__ import annotations

import math
from pathlib import Path

from .. import config

# XLM-RoBERTa 的 pad id 是 1（不是 0，0 是 <s>）
_PAD_ID = 1

_SESSION = None
_TOKENIZER = None
_TRIED = False


def _model_path() -> Path | None:
    """优先 int8，其次 fp32。返回实际存在的 onnx 文件。"""
    base = Path(config.RERANKER_MODEL_DIR)
    for name in ("model_int8.onnx", "model.onnx", "model_quantized.onnx"):
        for candidate in (base / "onnx" / name, base / name):
            if candidate.exists():
                return candidate
    return None


def available() -> bool:
    """模型文件和运行时都齐了才返回 True。"""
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
    if path is None:
        return False

    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        tok_path = Path(config.RERANKER_MODEL_DIR) / "tokenizer.json"
        if not tok_path.exists():
            return False

        tok = Tokenizer.from_file(str(tok_path))
        tok.enable_truncation(max_length=config.RERANKER_MAX_LENGTH)
        tok.enable_padding(pad_id=_PAD_ID, pad_token="<pad>")

        opts = ort.SessionOptions()
        # 实测 12 核机器上跑 12 条候选：2→1862ms、4→1173ms、8→791ms、12→1668ms。
        # 线程数超过物理核一半后调度开销吃掉收益，所以默认 8 而不是全给。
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
    """返回每条 passage 与 query 的相关性（sigmoid 后的 0~1）。

    失败（模型缺失、推理异常）返回 None，由调用方决定怎么兜底 ——
    这里不抛异常，因为重排只是"锦上添花"，不该让整个请求挂掉。
    """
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
        # bge-reranker 输出单个 logit，sigmoid 后才是可解释的相关性
        return [1.0 / (1.0 + math.exp(-float(x))) for x in logits.reshape(-1)]
    except Exception:
        return None


def reset() -> None:
    """测试用：清掉已加载的 session。"""
    global _SESSION, _TOKENIZER, _TRIED
    _SESSION = None
    _TOKENIZER = None
    _TRIED = False
