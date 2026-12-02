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

# ── cross-encoder 重排（可选）──────────────────────────────────────────────
# 为什么默认开：BM25 top20 能召回 0.964，top5 只有 0.764，瓶颈明确在排序（§40）。
# 为什么可以默认开却不强制：模型文件不进 git，没下载时 available() 返回 False，
#   自动回落到启发式重排，clone 下来照样能跑。
# A/B 对比：ENABLE_RERANKER=0 走旧逻辑。
ENABLE_RERANKER = os.getenv("ENABLE_RERANKER", "1") not in ("0", "false", "False")
RERANKER_MODEL_DIR = os.getenv("RERANKER_MODEL_DIR", "models/bge-reranker-base")
# 256 足够覆盖一条 policy 条款；512 会让 CPU 上的耗时翻倍，收益很小。
RERANKER_MAX_LENGTH = int(os.getenv("RERANKER_MAX_LENGTH", 256))
# 实测这台 12 核机器上 12 条候选：2 线程 1862ms / 4 线程 1173ms / 8 线程 791ms / 12 线程 1668ms。
# 12 线程反而变慢 —— 线程数超过物理核一半后调度开销吃掉收益。
RERANKER_THREADS = int(os.getenv("RERANKER_THREADS", 8))

# 闸门：按风险等级分档（L2/L3 恒走人工，不参与打分）
GATE_THRESHOLD = {
    "L0": float(os.getenv("GATE_L0", 0.65)),
    "L1": float(os.getenv("GATE_L1", 0.75)),
    "L2": 9.99,
    "L3": 9.99,
}

# 开了 cross-encoder 之后，rerank_score 从「0.6×BM25饱和分 + 0.4×覆盖率」换成
# sigmoid(logit)，整体分布下移（平均置信度 0.526 → 0.502），原来按启发式分数
# 标定的 0.65 会显得偏严。这两组阈值分别是两种分数尺度上标定出来的：
#   启发式 0.65 → 拒答 0.883 / 误拒 0.164
#   交叉编码 0.58 → 拒答 0.917 / 误拒 0.171 / 转人工 0.395
# 不做成"全局降阈值"，是因为没下模型的人仍走启发式，那一档的标定不能被改坏。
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
