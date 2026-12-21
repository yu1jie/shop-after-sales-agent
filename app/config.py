"""全局配置：所有可调参数集中在这里。"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def _load_dotenv(path: Path) -> None:
    """极简 .env 读取；只填充尚未存在的环境变量。"""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value

_load_dotenv(ROOT / ".env")

# 数据
DB_PATH = Path(os.getenv("SHOP_DB", ROOT / "mock" / "shop.db"))
CHUNK_FILE = Path(os.getenv("CHUNK_FILE", ROOT / "data" / "chunks.jsonl"))
# 多轮会话槽位存活时长（小时）：超过该时长没新消息即过期，load 视为无会话并清理
SESSION_TTL_HOURS = float(os.getenv("SESSION_TTL_HOURS", 24))

# LLM（留空则离线模式，全链路仍可跑通）
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_MODEL_SMALL = os.getenv("LLM_MODEL_SMALL", LLM_MODEL)
LLM_ENABLE_THINKING = os.getenv("LLM_ENABLE_THINKING", "0") == "1"
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", 60))
# 生成上限：reasoning token 也吃这个预算，太小会把 120 字答案从中间截断（见 lessons §49）
COMPOSE_MAX_TOKENS = int(os.getenv("COMPOSE_MAX_TOKENS", 800))

# Embedding（留空则只用 BM25）
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")
# 检索
TOP_K_RETRIEVE = int(os.getenv("TOP_K_RETRIEVE", 20))
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", 5))
RRF_K = 60
ENABLE_VECTOR = os.getenv("ENABLE_VECTOR", "1") not in ("0", "false", "False")

# cross-encoder 重排（可选；没下模型时 available() 为 False，自动回落启发式）
ENABLE_RERANKER = os.getenv("ENABLE_RERANKER", "1") not in ("0", "false", "False")
RERANKER_MODEL_DIR = os.getenv("RERANKER_MODEL_DIR", "models/bge-reranker-base")
RERANKER_MAX_LENGTH = int(os.getenv("RERANKER_MAX_LENGTH", 256))
RERANKER_THREADS = int(os.getenv("RERANKER_THREADS", 8))

# 闸门：按风险等级分档（L2/L3 恒走人工）
GATE_THRESHOLD = {
    "L0": float(os.getenv("GATE_L0", 0.65)),
    "L1": float(os.getenv("GATE_L1", 0.75)),
    "L2": 9.99,
    "L3": 9.99,
}

# 开启 cross-encoder 后 rerank_score 换成 sigmoid(logit)，用另一套标定阈值
GATE_THRESHOLD_CROSS = {
    "L0": float(os.getenv("GATE_L0_CROSS", 0.58)),
    "L1": float(os.getenv("GATE_L1_CROSS", 0.68)),
    "L2": 9.99,
    "L3": 9.99,
}

CONFIDENCE_WEIGHTS = {
    "rerank_top1": 0.35,
    "citation_coverage": 0.25,
    "self_consistency": 0.20,
    "retrieval_agreement": 0.10,
    "risk": 0.10,
}

RISK_PENALTY = {"L0": 0.0, "L1": 0.2, "L2": 1.0, "L3": 1.0}

# Agent
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", 5))
TOOL_TIMEOUT_SECONDS = int(os.getenv("TOOL_TIMEOUT_SECONDS", 8))
