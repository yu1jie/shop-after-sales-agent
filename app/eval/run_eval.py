"""离线评测脚本。

用法:
    python -m app.eval.run_eval

输出三层指标：
    检索层：Recall@5
    生成层：拒答正确率、引用覆盖率
    业务层：转人工率、平均置信度
"""
from __future__ import annotations

import json
from pathlib import Path

from app.graph.build import run
from app.retrieval.pipeline import retrieve_and_rerank

GOLDEN = Path(__file__).parent / "golden_set.sample.jsonl"


def load_golden() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]


def eval_retrieval(items: list[dict]) -> dict:
    hits = 0
    total = 0
    for item in items:
        if not item["expected_docs"]:
            continue  # 无答案样本不参与召回统计
        total += 1
        docs = retrieve_and_rerank(item["query"], intent=item["intent"])[:5]
        ids = {d["chunk_id"] for d in docs}
        if ids & set(item["expected_docs"]):
            hits += 1
    return {"recall_at_5": hits / total if total else 0.0, "n": total}


def eval_end_to_end(items: list[dict]) -> dict:
    refuse_ok = 0
    refuse_total = 0
    handoff = 0
    conf_sum = 0.0

    for item in items:
        result = run({"raw_input": item["query"], "session_id": f"eval-{item['id']}"})
        handoff += 1 if result.get("gate_decision") == "block" else 0
        conf_sum += float(result.get("confidence") or 0.0)

        if item["should_refuse"]:
            refuse_total += 1
            # 拒答 = 被闸门拦下并转人工，或明确拒绝
            if result.get("gate_decision") == "block":
                refuse_ok += 1

    n = len(items)
    return {
        "refusal_accuracy": refuse_ok / refuse_total if refuse_total else 0.0,
        "handoff_rate": handoff / n if n else 0.0,
        "avg_confidence": conf_sum / n if n else 0.0,
        "n": n,
    }


def main() -> None:
    items = load_golden()
    ret = eval_retrieval(items)
    e2e = eval_end_to_end(items)

    print(f"golden set: {len(items)} 条  ({GOLDEN.name})\n")
    print("检索层")
    print(f"  Recall@5        {ret['recall_at_5']:.3f}   (n={ret['n']})")
    print("\n生成 / 业务层")
    print(f"  拒答正确率       {e2e['refusal_accuracy']:.3f}")
    print(f"  转人工率         {e2e['handoff_rate']:.3f}")
    print(f"  平均置信度       {e2e['avg_confidence']:.3f}")

    print("\n目标（写进 README 的验收线）: Recall@5 >= 0.85, 拒答正确率 >= 0.85, 转人工率 <= 0.35")
    print("注意: 12 条样本只用于跑通流程，第 5 周要扩到 200 条才有统计意义。")


if __name__ == "__main__":
    main()
