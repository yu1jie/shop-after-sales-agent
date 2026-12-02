"""全局配置。所有可调参数集中在这里，方便压测和阈值标定时改。"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """极简 .env 读取，避免为一个小项目引入 python-dotenv 依赖。

    只填充尚未存在的环境变量，命令行显式设置的值优先级更高。
    """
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

# LLM（OpenAI 兼容接口；留空则进入离线模式，全链路仍可跑通）
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_MODEL_SMALL = os.getenv("LLM_MODEL_SMALL", LLM_MODEL)
# 客服场景不需要长思考，默认关闭；开启后首 token 延迟会明显上升
LLM_ENABLE_THINKING = os.getenv("LLM_ENABLE_THINKING", "0") == "1"
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", 60))

# Embedding（留空则只用 BM25，向量检索降级）
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")

# 检索
TOP_K_RETRIEVE = int(os.getenv("TOP_K_RETRIEVE", 20))
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", 5))
RRF_K = 60
# 本地 LSA 向量检索开关。默认开：它是纯 numpy 的，离线可复现，
# 不依赖外部 embedding 服务，所以没有"没配 key 就降级"的理由。
# 关掉它可以直接对照纯 BM25 的效果（ STUDY=VECTOR 0 对比实验用）。
ENABLE_VECTOR = os.getenv("ENABLE_VECTOR", "1") not in ("0", "false", "False")

# 闸门：按风险等级分档（L2/L3 恒走人工，不参与打分）
GATE_THRESHOLD = {
    "L0": float(os.getenv("GATE_L0", 0.65)),
    "L1": float(os.getenv("GATE_L1", 0.75)),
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
