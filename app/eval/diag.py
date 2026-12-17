"""归因诊断：区分「检索找不到」与「闸门拦错」。

用法：python -m app.eval.diag [--skip-timing] [--topk 10] [--limit 20] [--json]
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from typing import Any

from app import config
from app.graph import pipeline
from app.graph.build import run
from app.retrieval.index import get_index

from .run_eval import FULL, load_items

def _first_gold_pos(docs: list[dict], gold: list[str] | set[str]) -> int | None:
    wanted = set(gold)
    return next((pos for pos, doc in enumerate(docs, 1) if doc["chunk_id"] in wanted), None)

def _bucket_of(pos: int | None, top_k: int) -> str:
    if pos is None:
        return "absent"
    if pos == 1:
        return "top1"
    if pos <= 5:
        return "top2-5"
    if pos <= 10:
        return "top6-10"
    return f"top11-{top_k}"

def _measure_prestage(items: list[dict], n: int) -> float:
    queries = [it["query"] for it in items[:n]]
    if not queries:
        return 0.0
    t0 = time.perf_counter()
    for q in queries:
        pipeline.run_until_compose({"raw_input": q, "session_id": "diag-timing"})
    return (time.perf_counter() - t0) / len(queries) * 1000

def analyse(items: list[dict], top_k: int = 20, timing_n: int | None = 60) -> dict[str, Any]:
    index = get_index()
    answerable = [it for it in items if it.get("expected_docs")]
    buckets = {k: 0 for k in ("top1", "top2-5", "top6-10", f"top11-{top_k}", "absent")}
    by_cat: dict[str, dict[str, float]] = defaultdict(
        lambda: {"n": 0, "rank_sum": 0.0, "top5": 0, "block": 0}
    )
    quad = {"hit_block": 0, "hit_pass": 0, "miss_block": 0, "miss_pass": 0}

    for it in answerable:
        query = it["query"]
        # ① 纯 BM25：绕开整张图
        pos = _first_gold_pos(index.search(query, top_k=top_k), it["expected_docs"])
        buckets[_bucket_of(pos, top_k)] += 1

        # ② 图上真实结果
        result = run({"raw_input": query, "session_id": f"diag-{it['id']}"})
        hit = bool({d["chunk_id"] for d in (result.get("reranked") or [])[:5]} & set(it["expected_docs"]))
        blocked = result.get("gate_decision") == "block"

        s = by_cat[it.get("category", "policy")]
        s["n"] += 1
        s["rank_sum"] += pos if pos else top_k + 1
        s["top5"] += 1 if hit else 0
        s["block"] += 1 if blocked else 0
        quad[("hit_" if hit else "miss_") + ("block" if blocked else "pass")] += 1

    timing = None if timing_n is None else _measure_prestage(items, timing_n)
    return {
        "n_total": len(items),
        "n_answerable": len(answerable),
        "top_k": top_k,
        "rank_buckets": buckets,
        "per_category": {
            k: {
                "n": int(v["n"]),
                "avg_rank": v["rank_sum"] / v["n"],
                "top5": v["top5"] / v["n"],
                "block_rate": v["block"] / v["n"],
            } for k, v in by_cat.items()
        },
        "quadrant": quad,
        "timing_ms_per_query": timing,
        "timing_n": timing_n,
    }

def render(report: dict[str, Any]) -> None:
    n = report["n_answerable"]
    print(f"可回答样本 n={n} / 全量 {report['n_total']} 条  （gold 窗口 top_{report['top_k']}）\n")

    print("① 纯 BM25 的 gold 排名分布（绕开图，不经过 normalize / SKU 直达 / OOV 截断 / rerank）")
    for name, count in report["rank_buckets"].items():
        pct = count / n * 100 if n else 0.0
        print(f"   {name:<12}{count:>4}  {pct:>5.1f}%")

    print("\n② ③ 分类别：gold 平均排名 / top5 命中 / 被闸门拦下")
    print(f"   {'类别':<12}{'n':>4}{'平均排名':>9}{'top5':>7}{'拦截率':>8}")
    for cat, v in sorted(report["per_category"].items()):
        print(f"   {cat:<12}{v['n']:>4}{v['avg_rank']:>9.1f}"
              f"{v['top5']:>7.2f}{v['block_rate']:>8.2f}")

    q = report["quadrant"]
    hit_n = q["hit_block"] + q["hit_pass"]
    miss_n = q["miss_block"] + q["miss_pass"]
    print("\n④ 召回 × 闸门 四象限（判断该改检索还是改闸门）")
    print(f"   召回命中 n={hit_n:<4} 被拦 {q['hit_block']:<4}"
          f"({q['hit_block'] / hit_n * 100 if hit_n else 0:>5.1f}%)   ← 高则闸门误杀")
    print(f"   召回未中 n={miss_n:<4} 被拦 {q['miss_block']:<4}"
          f"({q['miss_block'] / miss_n * 100 if miss_n else 0:>5.1f}%)   ← 高则检索缺失")
    if hit_n and q["hit_block"] == 0:
        print("   结论：闸门从未拦下「有证据」的问题，问题在检索层，调阈值无效。")

    if report["timing_ms_per_query"] is None:
        print("\n⑤ 前置耗时：已跳过（--skip-timing）")
    else:
        print(f"\n⑤ 前置耗时（normalize→retrieve→agent，不含生成）")
        print(f"   平均 {report['timing_ms_per_query']:.1f} ms/条"
              f"（{report['timing_n']} 条，含 jieba 分词与 BM25）")

def main() -> None:
    parser = argparse.ArgumentParser(description="检索与闸门的归因诊断")
    parser.add_argument("--topk", type=int, default=20, help="纯 BM25 的 gold 排名窗口（默认 20）")
    parser.add_argument("--timing-n", type=int, default=60, help="耗时测量样本数（默认 60）")
    parser.add_argument("--skip-timing", action="store_true", help="跳过耗时段")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条，冒烟用（默认全量）")
    parser.add_argument("--online", action="store_true", help="走真实模型（默认强制离线）")
    parser.add_argument("--json", action="store_true", help="输出 JSON 而非表格")
    args = parser.parse_args()

    if not args.online:
        config.LLM_API_KEY = ""

    items = load_items(FULL)
    items = items[:args.limit] if args.limit else items
    report = analyse(items, top_k=args.topk, timing_n=None if args.skip_timing else args.timing_n)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        render(report)

if __name__ == "__main__":
    main()
