"""全局配置：所有可调参数集中在这里。"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if (env_file := ROOT / ".env").exists():
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        if (line := raw.strip()) and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            if k := k.strip():
                os.environ.setdefault(k, v.strip().strip('"').strip("'"))

_env = lambda k, d="", cast=str: cast(os.getenv(k, d))
_flag = lambda k: os.getenv(k, "1").lower() not in ("0", "false")

DB_PATH = Path(_env("SHOP_DB", ROOT / "mock" / "shop.db"))
CHUNK_FILE = Path(_env("CHUNK_FILE", ROOT / "data" / "chunks.jsonl"))
SESSION_TTL_HOURS = _env("SESSION_TTL_HOURS", 24, float)  # 多轮槽位过期时长

# LLM（留空走离线模式）
LLM_API_KEY, LLM_BASE_URL, LLM_MODEL = (_env(f"LLM_{k}") for k in ("API_KEY", "BASE_URL", "MODEL"))
LLM_MODEL_SMALL = _env("LLM_MODEL_SMALL", LLM_MODEL)
LLM_ENABLE_THINKING = _env("LLM_ENABLE_THINKING", "0") == "1"
LLM_TIMEOUT_SECONDS = _env("LLM_TIMEOUT_SECONDS", 60, int)
COMPOSE_MAX_TOKENS = _env("COMPOSE_MAX_TOKENS", 800, int)  # 含 reasoning token 预算（§49）
EMBEDDING_API_KEY, EMBEDDING_BASE_URL, EMBEDDING_MODEL = (_env(f"EMBEDDING_{k}") for k in ("API_KEY", "BASE_URL", "MODEL"))

# 检索与 cross-encoder 重排
TOP_K_RETRIEVE, TOP_K_RERANK, RRF_K = _env("TOP_K_RETRIEVE", 20, int), _env("TOP_K_RERANK", 5, int), 60
ENABLE_VECTOR, ENABLE_RERANKER = _flag("ENABLE_VECTOR"), _flag("ENABLE_RERANKER")
RERANKER_MODEL_DIR = _env("RERANKER_MODEL_DIR", "models/bge-reranker-base")
RERANKER_MAX_LENGTH, RERANKER_THREADS = _env("RERANKER_MAX_LENGTH", 256, int), _env("RERANKER_THREADS", 8, int)

# 闸门阈值（启发式 / cross-encoder 分两套标定，L2/L3 恒转人工）
GATE_THRESHOLD = {"L0": _env("GATE_L0", 0.65, float), "L1": _env("GATE_L1", 0.75, float), "L2": 9.99, "L3": 9.99}
GATE_THRESHOLD_CROSS = {"L0": _env("GATE_L0_CROSS", 0.58, float), "L1": _env("GATE_L1_CROSS", 0.68, float), "L2": 9.99, "L3": 9.99}
CONFIDENCE_WEIGHTS = {"rerank_top1": 0.35, "citation_coverage": 0.25, "self_consistency": 0.20, "retrieval_agreement": 0.10, "risk": 0.10}
RISK_PENALTY = {"L0": 0.0, "L1": 0.2, "L2": 1.0, "L3": 1.0}
MAX_AGENT_STEPS, TOOL_TIMEOUT_SECONDS = _env("MAX_AGENT_STEPS", 5, int), _env("TOOL_TIMEOUT_SECONDS", 8, int)
