"""下载 cross-encoder 重排模型（bge-reranker-base int8 ONNX，默认走 hf-mirror）。

用法：
    python scripts/download_model.py            # int8 266MB
    python scripts/download_model.py --official # 官方站
    python scripts/download_model.py --fp32     # fp32 1.1GB
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

INT8_FILES = [
    "onnx/model_int8.onnx",
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "special_tokens_map.json",
]
FP32_FILES = ["onnx/model.onnx", *INT8_FILES[1:]]
TARGET = Path("models/bge-reranker-base")

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true", help="走 huggingface.co 而不是镜像")
    ap.add_argument("--fp32", action="store_true", help="下载 1.1GB 的 fp32 版")
    args = ap.parse_args()

    if not args.official:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("缺少 huggingface-hub，先执行：pip install huggingface-hub")
        return 1

    repo = "BAAI/bge-reranker-base" if args.fp32 else "Xenova/bge-reranker-base"
    files = FP32_FILES if args.fp32 else INT8_FILES

    TARGET.mkdir(parents=True, exist_ok=True)
    for f in files:
        print(f"下载 {f} ...", flush=True)
        hf_hub_download(repo, f, local_dir=str(TARGET))

    for junk in [*TARGET.rglob("*.metadata"), *TARGET.rglob("CACHEDIR.TAG")]:
        junk.unlink(missing_ok=True)

    print("\n自检：")
    sys.path.insert(0, str(Path.cwd()))
    from app.retrieval import reranker

    if not reranker.available():
        print("  加载失败 —— 检查 models/bge-reranker-base/onnx/ 下有没有 .onnx 文件")
        return 1

    scores = reranker.score(
        "鞋底开胶了能退吗",
        [
            "服饰、鞋靴、小家电自签收次日起 15 个自然日内出现开线、开胶、断底等质量问题，可申请退换。",
            "食品出现变质、漏气、过期、异物，自签收次日起 7 个自然日内可申请退款。",
        ],
    )
    if not scores:
        print("  推理失败")
        return 1
    print(f"  相关条款 {scores[0]:.3f} | 无关条款 {scores[1]:.3f}")
    print("  分数拉得开就说明模型正常。" if scores[0] > scores[1] else "  警告：排序反了，模型可能损坏")
    return 0

if __name__ == "__main__":
    sys.exit(main())
