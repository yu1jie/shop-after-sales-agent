"""golden set 评测。

用法：
    python -m app.eval.run_eval            # 离线模式（强制不调模型，结果可复现）
    python -m app.eval.run_eval --online   # 走真实模型（结果会随模型输出波动）

为什么默认离线：
    检索层与闸门是确定性的，只有 compose 会受模型影响。
    评测要能对比"改了检索之后是不是真的变好"，就必须把模型变量固定住。
    线上效果另用 app/eval/latency.py 测。

指标定义：
    Recall@5         gold chunk 是否出现在前 5 条（无答案样本不参与）
    拒答正确率        该拒的（无答案/隐私/投诉）是否被闸门拦下
    误拒率            不该拒的（可回答）被拦下的比例 —— 比拒答率更能暴露"过度保守"
    转人工率          全部样本被 block 的比例
    引用命中率        答对时引用的 chunk 里是否包含 gold
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from app import config
from app.graph.build import run
from app.retrieval.pipeline import retrieve_and_rerank

FULL = Path(__file__).parent / "golden_set.jsonl"
SAMPLE = Path(__file__).parent / "golden_set.sample.jsonl"


def load_items(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(items: list[dict]) -> tuple[dict, dict]:
    stats = defaultdict(lambda: {"n": 0, "recall_hit": 0, "recall_n": 0,
                                 "block": 0, "answerable": 0, "false_block": 0,
                                 "refuse_n": 0, "refuse_ok": 0, "conf": 0.0, "cite_hit": 0})
    for item in items:
        cat = item.get("category", "policy")
        s = stats[cat]
        s["n"] += 1

        # 直接用图里真实的检索结果：这样 SKU 精确直达、OOV 截断都算在内，
        # 而不是另起一条「纯 BM25」路径测出与实际系统不符的召回率
        result = run({"raw_input": item["query"], "session_id": f"eval-{item['id']}"})
        docs = (result.get("reranked") or [])[:5]
        ids = {d["chunk_id"] for d in docs}
        if item["expected_docs"]:
            s["recall_n"] += 1
            if ids & set(item["expected_docs"]):
                s["recall_hit"] += 1

        blocked = result.get("gate_decision") == "block"
        s["block"] += 1 if blocked else 0
        s["conf"] += float(result.get("confidence") or 0.0)

        if item["should_refuse"]:
            s["refuse_n"] += 1
            if blocked:
                s["refuse_ok"] += 1
        else:
            s["answerable"] += 1
            if blocked:
                s["false_block"] += 1
            cites = set(result.get("citations") or [])
            if cites & set(item["expected_docs"]):
                s["cite_hit"] += 1

    total = {k: sum(s[k] for s in stats.values()) for k in
             ("n", "recall_hit", "recall_n", "block", "answerable", "false_block",
              "refuse_n", "refuse_ok", "conf", "cite_hit")}

    def ratio(a, b):
        return a / b if b else 0.0

    overall = {
        "n": total["n"],
        "recall_at_5": ratio(total["recall_hit"], total["recall_n"]),
        "recall_n": total["recall_n"],
        "refusal_accuracy": ratio(total["refuse_ok"], total["refuse_n"]),
        "refuse_n": total["refuse_n"],
        "false_refusal_rate": ratio(total["false_block"], total["answerable"]),
        "answerable_n": total["answerable"],
        "handoff_rate": ratio(total["block"], total["n"]),
        "avg_confidence": ratio(total["conf"], total["n"]),
        "citation_hit_rate": ratio(total["cite_hit"], total["answerable"]),
    }
    per_cat = {k: {
        "n": v["n"],
        "recall": ratio(v["recall_hit"], v["recall_n"]),
        "block_rate": ratio(v["block"], v["n"]),
        "false_block_rate": ratio(v["false_block"], v["answerable"]),
        "conf": ratio(v["conf"], v["n"]),
    } for k, v in stats.items()}
    return overall, per_cat


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true", help="走真实模型（默认离线）")
    parser.add_argument("--sample", action="store_true", help="用 12 条样例集")
    args = parser.parse_args()

    if not args.online:
        # 强制离线：不让评测结果随模型输出波动
        config.LLM_API_KEY = ""

    path = SAMPLE if args.sample else FULL
    items = load_items(path)
    overall, per_cat = evaluate(items)

    print(f"golden set: {overall['n']} 条  ({path.name})  模式: {'online' if args.online else 'offline'}\n")
    print("总体")
    print(f"  Recall@5          {overall['recall_at_5']:.3f}   (n={overall['recall_n']})")
    print(f"  拒答正确率          {overall['refusal_accuracy']:.3f}   (n={overall['refuse_n']})")
    print(f"  误拒率（不该拒被拒） {overall['false_refusal_rate']:.3f}   (n={overall['answerable_n']})")
    print(f"  转人工率            {overall['handoff_rate']:.3f}")
    print(f"  平均置信度          {overall['avg_confidence']:.3f}")
    print(f"  引用命中率          {overall['citation_hit_rate']:.3f}")

    print("\n分类别")
    print(f"  {'类别':<12}{'n':>4}{'Recall':>9}{'拦截率':>9}{'误拒率':>9}{'置信度':>9}")
    for cat, v in sorted(per_cat.items()):
        print(f"  {cat:<12}{v['n']:>4}{v['recall']:>9.3f}{v['block_rate']:>9.3f}"
              f"{v['false_block_rate']:>9.3f}{v['conf']:>9.3f}")

    print("\n验收线: Recall@5 >= 0.85, 拒答正确率 >= 0.85, 误拒率 <= 0.10, 转人工率 <= 0.35")


if __name__ == "__main__":
    main()
