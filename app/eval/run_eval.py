"""golden set 评测：python -m app.eval.run_eval [--online] [--sample]"""
from __future__ import annotations

import argparse, json
from collections import defaultdict
from pathlib import Path
from app import config
from app.graph.build import run

FULL, SAMPLE = Path(__file__).parent / "golden_set.jsonl", Path(__file__).parent / "golden_set.sample.jsonl"
_FIELDS = ("n", "recall_hit", "recall_n", "block", "answerable", "false_block", "refuse_n", "refuse_ok", "conf", "cite_hit")

def load_items(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

def evaluate(items: list[dict]) -> tuple[dict, dict]:
    stats = defaultdict(lambda: dict.fromkeys(_FIELDS, 0))
    for it in items:
        s = stats[it.get("category", "policy")]
        s["n"] += 1
        res, expected = run({"raw_input": it["query"], "session_id": f"eval-{it['id']}"}), set(it["expected_docs"])
        if expected:
            s["recall_n"] += 1
            s["recall_hit"] += bool({d["chunk_id"] for d in (res.get("reranked") or [])[:5]} & expected)
        blocked = res.get("gate_decision") == "block"
        s["block"] += blocked
        s["conf"] += float(res.get("confidence") or 0.0)
        if it["should_refuse"]:
            s["refuse_n"] += 1
            s["refuse_ok"] += blocked
        else:
            s["answerable"] += 1
            s["false_block"] += blocked
            s["cite_hit"] += bool(set(res.get("citations") or []) & expected)
    tot = {k: sum(s[k] for s in stats.values()) for k in _FIELDS}
    ratio = lambda a, b: a / b if b else 0.0
    overall = {
        "n": tot["n"], "recall_at_5": ratio(tot["recall_hit"], tot["recall_n"]), "recall_n": tot["recall_n"],
        "refusal_accuracy": ratio(tot["refuse_ok"], tot["refuse_n"]), "refuse_n": tot["refuse_n"],
        "false_refusal_rate": ratio(tot["false_block"], tot["answerable"]), "answerable_n": tot["answerable"],
        "handoff_rate": ratio(tot["block"], tot["n"]), "avg_confidence": ratio(tot["conf"], tot["n"]),
        "citation_hit_rate": ratio(tot["cite_hit"], tot["answerable"]),
    }
    per_cat = {k: {"n": v["n"], "recall": ratio(v["recall_hit"], v["recall_n"]), "block_rate": ratio(v["block"], v["n"]),
                   "false_block_rate": ratio(v["false_block"], v["answerable"]), "conf": ratio(v["conf"], v["n"])} for k, v in stats.items()}
    return overall, per_cat

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--online", action="store_true", help="走真实模型（默认离线）")
    ap.add_argument("--sample", action="store_true", help="用 12 条样例集")
    args = ap.parse_args()
    if not args.online:
        config.LLM_API_KEY = ""
    path = SAMPLE if args.sample else FULL
    o, per_cat = evaluate(load_items(path))
    print(f"golden set: {o['n']} 条  ({path.name})  模式: {'online' if args.online else 'offline'}\n\n总体")
    for lbl, val, extra in (
        ("Recall@5         ", o["recall_at_5"], f"   (n={o['recall_n']})"),
        ("拒答正确率         ", o["refusal_accuracy"], f"   (n={o['refuse_n']})"),
        ("误拒率（不该拒被拒）", o["false_refusal_rate"], f"   (n={o['answerable_n']})"),
        ("转人工率           ", o["handoff_rate"], ""), ("平均置信度         ", o["avg_confidence"], ""),
        ("引用命中率         ", o["citation_hit_rate"], ""),
    ):
        print(f"  {lbl} {val:.3f}{extra}")
    print(f"\n分类别\n  {'类别':<12}{'n':>4}{'Recall':>9}{'拦截率':>9}{'误拒率':>9}{'置信度':>9}")
    for cat, v in sorted(per_cat.items()):
        print(f"  {cat:<12}{v['n']:>4}{v['recall']:>9.3f}{v['block_rate']:>9.3f}{v['false_block_rate']:>9.3f}{v['conf']:>9.3f}")
    print("\n验收线: Recall@5 >= 0.85, 拒答正确率 >= 0.85, 误拒率 <= 0.10, 转人工率 <= 0.35")

if __name__ == "__main__":
    main()
