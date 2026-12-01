"""归因诊断：区分「检索找不到」与「闸门拦错」。

用法：
    python -m app.eval.diag                   # 全部四段
    python -m app.eval.diag --skip-timing     # 跳过耗时段
    python -m app.eval.diag --topk 10         # 换 gold 排名窗口
    python -m app.eval.diag --limit 20        # 只跑前 20 条（冒烟）
    python -m app.eval.diag --json            # 机器可读输出

和 run_eval.py 的分工：
    run_eval 回答「现在多少分」—— Recall@5 / 误拒率 / 转人工率。
    diag     回答「分为什么低」—— 是检索没找到，还是闸门拦错了。

    只看误拒率很容易误判成「闸门太严」，然后去降阈值。
    正确的问法是：被拦下的那些问题，检索到底有没有给到证据？
        召回命中 + 被拦  → 闸门误杀，改闸门
        召回未中 + 被拦  → 检索缺失，改闸门毫无意义
    第 ④ 段就是这个四象限交叉表，它是判断"该改哪一层"的唯一依据。

    第 ① 段故意绕开图直接调 index.search()，不经过 normalize / SKU 精确直达 /
    OOV 截断 / rerank，测的是「最原始的 BM25 能力」。
    和第 ② 段的图上结果对比，就能看出各个后处理环节各自贡献了多少召回。

注意：
    默认强制离线（LLM_API_KEY 置空）。检索与闸门都是确定性的，带上模型会让
    排名和置信度随输出漂移，前后两次跑出来的数就没法对比了。
    跑动会往 review_queue 写工单（gate block 时），这是 mock 库，可接受。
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
    """gold chunk 在结果里的 1-based 位置，没出现返回 None。"""
    wanted = set(gold)
    for pos, doc in enumerate(docs, 1):
        if doc["chunk_id"] in wanted:
            return pos
    return None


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
    """前置链路（normalize → guard → classify → retrieve → agent）的平均毫秒数。"""
    queries = [it["query"] for it in items[:n]]
    if not queries:
        return 0.0
    t0 = time.perf_counter()
    for q in queries:
        pipeline.run_until_compose({"raw_input": q, "session_id": "diag-timing"})
    return (time.perf_counter() - t0) / len(queries) * 1000


def analyse(
    items: list[dict],
    top_k: int = 20,
    timing_n: int | None = 60,
) -> dict[str, Any]:
    """跑完全部分析，返回结构化结果（渲染与 --json 共用）。"""
    index = get_index()
    answerable = [it for it in items if it.get("expected_docs")]

    buckets: dict[str, int] = {k: 0 for k in
                               ("top1", "top2-5", "top6-10", f"top11-{top_k}", "absent")}
    # 未命中时用 top_k+1 兜底计入平均排名，避免把 absent 算成第 1 名
    MISS_RANK = top_k + 1
    by_cat: dict[str, dict[str, float]] = defaultdict(
        lambda: {"n": 0, "rank_sum": 0.0, "top5": 0, "block": 0}
    )
    quad = {"hit_block": 0, "hit_pass": 0, "miss_block": 0, "miss_pass": 0}

    for it in answerable:
        query = it["query"]
        cat = it.get("category", "policy")

        # ① 纯 BM25：绕开整张图，只看最原始的检索能力
        raw_docs = index.search(query, top_k=top_k)
        pos = _first_gold_pos(raw_docs, it["expected_docs"])
        buckets[_bucket_of(pos, top_k)] += 1

        # ② 图上真实结果：SKU 直达 / OOV 截断 / rerank / 闸门都算在内
        result = run({"raw_input": query, "session_id": f"diag-{it['id']}"})
        top5_ids = {d["chunk_id"] for d in (result.get("reranked") or [])[:5]}
        hit = bool(top5_ids & set(it["expected_docs"]))
        blocked = result.get("gate_decision") == "block"

        s = by_cat[cat]
        s["n"] += 1
        s["rank_sum"] += pos if pos else MISS_RANK
        s["top5"] += 1 if hit else 0
        s["block"] += 1 if blocked else 0

        # ④ 四象限：召回结果 × 闸门结果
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
        # 与 run_eval 一致：钉住模型变量，保证两次跑的排名可比
        config.LLM_API_KEY = ""

    items = load_items(FULL)
    if args.limit:
        items = items[:args.limit]

    report = analyse(
        items,
        top_k=args.topk,
        timing_n=None if args.skip_timing else args.timing_n,
    )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        render(report)


if __name__ == "__main__":
    main()
