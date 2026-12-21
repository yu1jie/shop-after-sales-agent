"""归因诊断：python -m app.eval.diag [--skip-timing] [--topk 10] [--limit 20] [--json]"""
from __future__ import annotations

import argparse, json, time
from collections import defaultdict
from typing import Any
from app import config
from app.graph import pipeline
from app.graph.build import run
from app.retrieval.index import get_index
from .run_eval import FULL, load_items

def _bucket_of(pos: int | None, top_k: int) -> str:
    return "absent" if pos is None else ("top1" if pos == 1 else ("top2-5" if pos <= 5 else ("top6-10" if pos <= 10 else f"top11-{top_k}")))

def _measure_prestage(items: list[dict], n: int) -> float:
    if not (queries := [it["query"] for it in items[:n]]):
        return 0.0
    t0 = time.perf_counter()
    for q in queries:
        pipeline.run_until_compose({"raw_input": q, "session_id": "diag-timing"})
    return (time.perf_counter() - t0) / len(queries) * 1000

def analyse(items: list[dict], top_k: int = 20, timing_n: int | None = 60) -> dict[str, Any]:
    index, answerable = get_index(), [it for it in items if it.get("expected_docs")]
    buckets = dict.fromkeys(("top1", "top2-5", "top6-10", f"top11-{top_k}", "absent"), 0)
    by_cat: dict[str, dict[str, float]] = defaultdict(lambda: {"n": 0, "rank_sum": 0.0, "top5": 0, "block": 0})
    quad = dict.fromkeys(("hit_block", "hit_pass", "miss_block", "miss_pass"), 0)
    for it in answerable:
        q, wanted = it["query"], set(it["expected_docs"])
        pos = next((i for i, d in enumerate(index.search(q, top_k=top_k), 1) if d["chunk_id"] in wanted), None)
        buckets[_bucket_of(pos, top_k)] += 1
        res = run({"raw_input": q, "session_id": f"diag-{it['id']}"})
        hit = bool({d["chunk_id"] for d in (res.get("reranked") or [])[:5]} & wanted)
        blocked = res.get("gate_decision") == "block"
        s = by_cat[it.get("category", "policy")]
        s["n"] += 1
        s["rank_sum"] += pos or top_k + 1
        s["top5"] += hit
        s["block"] += blocked
        quad[("hit_" if hit else "miss_") + ("block" if blocked else "pass")] += 1
    return {
        "n_total": len(items), "n_answerable": len(answerable), "top_k": top_k, "rank_buckets": buckets,
        "per_category": {k: {"n": int(v["n"]), "avg_rank": v["rank_sum"] / v["n"], "top5": v["top5"] / v["n"],
                             "block_rate": v["block"] / v["n"]} for k, v in by_cat.items()},
        "quadrant": quad, "timing_ms_per_query": None if timing_n is None else _measure_prestage(items, timing_n), "timing_n": timing_n,
    }

def render(r: dict[str, Any]) -> None:
    n, q = r["n_answerable"], r["quadrant"]
    print(f"可回答样本 n={n} / 全量 {r['n_total']} 条  （gold 窗口 top_{r['top_k']}）\n\n① 纯 BM25 的 gold 排名分布（绕开图，不经过 normalize / SKU 直达 / OOV 截断 / rerank）")
    for name, cnt in r["rank_buckets"].items():
        print(f"   {name:<12}{cnt:>4}  {(cnt / n * 100 if n else 0.0):>5.1f}%")
    print(f"\n② ③ 分类别：gold 平均排名 / top5 命中 / 被闸门拦下\n   {'类别':<12}{'n':>4}{'平均排名':>9}{'top5':>7}{'拦截率':>8}")
    for cat, v in sorted(r["per_category"].items()):
        print(f"   {cat:<12}{v['n']:>4}{v['avg_rank']:>9.1f}{v['top5']:>7.2f}{v['block_rate']:>8.2f}")
    hit_n, miss_n = q["hit_block"] + q["hit_pass"], q["miss_block"] + q["miss_pass"]
    print(f"\n④ 召回 × 闸门 四象限（判断该改检索还是改闸门）\n   召回命中 n={hit_n:<4} 被拦 {q['hit_block']:<4}({(q['hit_block'] / hit_n * 100 if hit_n else 0):>5.1f}%)   ← 高则闸门误杀")
    print(f"   召回未中 n={miss_n:<4} 被拦 {q['miss_block']:<4}({(q['miss_block'] / miss_n * 100 if miss_n else 0):>5.1f}%)   ← 高则检索缺失")
    if hit_n and q["hit_block"] == 0:
        print("   结论：闸门从未拦下「有证据」的问题，问题在检索层，调阈值无效。")
    print("\n⑤ 前置耗时：已跳过（--skip-timing）" if r["timing_ms_per_query"] is None else
          f"\n⑤ 前置耗时（normalize→retrieve→agent，不含生成）\n   平均 {r['timing_ms_per_query']:.1f} ms/条（{r['timing_n']} 条，含 jieba 分词与 BM25）")

def main() -> None:
    ap = argparse.ArgumentParser(description="检索与闸门的归因诊断")
    for flag, kw in (("--topk", dict(type=int, default=20)), ("--timing-n", dict(type=int, default=60)),
                     ("--skip-timing", dict(action="store_true")), ("--limit", dict(type=int, default=0)),
                     ("--online", dict(action="store_true")), ("--json", dict(action="store_true"))):
        ap.add_argument(flag, **kw)
    args = ap.parse_args()
    if not args.online:
        config.LLM_API_KEY = ""
    items = load_items(FULL)
    rep = analyse(items[:args.limit] if args.limit else items, top_k=args.topk, timing_n=None if args.skip_timing else args.timing_n)
    print(json.dumps(rep, ensure_ascii=False, indent=2)) if args.json else render(rep)

if __name__ == "__main__":
    main()
