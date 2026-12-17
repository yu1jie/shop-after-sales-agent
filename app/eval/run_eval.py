"""golden set 评测。

用法：python -m app.eval.run_eval [--online] [--sample]（默认离线，结果可复现）
指标：Recall@5 / 拒答正确率 / 误拒率 / 转人工率 / 引用命中率。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from app import config
from app.graph.build import run

FULL = Path(__file__).parent / "golden_set.jsonl"
SAMPLE = Path(__file__).parent / "golden_set.sample.jsonl"
_FIELDS = ("n", "recall_hit", "recall_n", "block", "answerable", "false_block",
           "refuse_n", "refuse_ok", "conf", "cite_hit")

def load_items(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def evaluate(items: list[dict]) -> tuple[dict, dict]:
    stats = defaultdict(lambda: dict.fromkeys(_FIELDS, 0))
    for item in items:
        s = stats[item.get("category", "policy")]
        s["n"] += 1

        result = run({"raw_input": item["query"], "session_id": f"eval-{item['id']}"})
        ids = {d["chunk_id"] for d in (result.get("reranked") or [])[:5]}
        if item["expected_docs"]:
            s["recall_n"] += 1
            s["recall_hit"] += 1 if ids & set(item["expected_docs"]) else 0

        blocked = result.get("gate_decision") == "block"
        s["block"] += 1 if blocked else 0
        s["conf"] += float(result.get("confidence") or 0.0)

        if item["should_refuse"]:
            s["refuse_n"] += 1
            s["refuse_ok"] += 1 if blocked else 0
        else:
            s["answerable"] += 1
            s["false_block"] += 1 if blocked else 0
            if set(result.get("citations") or []) & set(item["expected_docs"]):
                s["cite_hit"] += 1

    total = {k: sum(s[k] for s in stats.values()) for k in _FIELDS}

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
    per_cat = {
        k: {
            "n": v["n"],
            "recall": ratio(v["recall_hit"], v["recall_n"]),
            "block_rate": ratio(v["block"], v["n"]),
            "false_block_rate": ratio(v["false_block"], v["answerable"]),
            "conf": ratio(v["conf"], v["n"]),
        }
        for k, v in stats.items()
    }
    return overall, per_cat

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true", help="走真实模型（默认离线）")
    parser.add_argument("--sample", action="store_true", help="用 12 条样例集")
    args = parser.parse_args()

    if not args.online:
        config.LLM_API_KEY = ""

    path = SAMPLE if args.sample else FULL
    overall, per_cat = evaluate(load_items(path))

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
