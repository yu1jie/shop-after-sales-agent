"""LLM 重排实验：用 mimo-flash 从 top20 挑 5 条，标定排序天花板（离线实验，不接线上）。

用法：python -m app.eval.rerank_llm [--limit 30] [--cands 20]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from .. import config, llm
from ..retrieval.lexicon import expand_query
from ..retrieval.pipeline import hybrid_search, rerank

PROMPT = """你是电商售后客服的检索重排器。

用户问题：
{query}

候选文档（共 {n} 条，已由关键词检索粗排）：
{cands}

任务：选出与用户问题最相关、且**能直接回答该问题**的 5 条文档。
判断标准：
1. 优先选真正包含答案的条款，不是词面相近但说的是别的事的条款
2. 商品类目要对得上（问鞋就选鞋，别选食品）
3. 政策类问题优先选具体规定，不要选总则/适用范围

只输出 JSON，不要解释：
{{"top5": ["chunk_id1", "chunk_id2", "chunk_id3", "chunk_id4", "chunk_id5"]}}"""

def _format_cands(docs: list[dict], snippet: int = 110) -> str:
    return "\n".join(
        f"[{i}] {d['chunk_id']} | {d.get('title', '')} | {(d.get('text') or '').replace(chr(10), ' ')[:snippet]}"
        for i, d in enumerate(docs, 1)
    )

def _llm_rerank(query: str, docs: list[dict]) -> list[str]:
    msg = [{"role": "user", "content": PROMPT.format(
        query=query, n=len(docs), cands=_format_cands(docs))}]
    # max_tokens 必须给足：mimo-flash 即使关 thinking 也要消耗约 270 推理 token
    out = llm.chat_json(msg, model=config.LLM_MODEL_SMALL, max_tokens=600)
    if not out:
        return []
    valid = {d["chunk_id"] for d in docs}
    ids = out.get("top5") or out.get("ids") or []
    return [i for i in ids if i in valid][:5]

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cands", type=int, default=20, help="喂给 LLM 的候选数")
    args = ap.parse_args()

    if not llm.available():
        print("没有配置 LLM_API_KEY，无法做 LLM 重排实验")
        return 1

    rows = [json.loads(l) for l in open("app/eval/golden_set.jsonl", encoding="utf-8")]
    ans = [r for r in rows if not r["should_refuse"] and r.get("expected_docs")]
    if args.limit:
        ans = ans[: args.limit]

    def work(r: dict) -> tuple[bool, bool, list[str]]:
        q = r["query"] + " " + expand_query(r["query"])
        cands = rerank(q, hybrid_search(q, top_k=config.TOP_K_RETRIEVE, intent=r.get("intent")),
                       top_k=args.cands)
        gold = set(r["expected_docs"])
        base5 = [d["chunk_id"] for d in cands[:5]]
        picked = _llm_rerank(r["query"], cands) or base5  # 解析失败回退词面重排
        return bool(set(base5) & gold), bool(set(picked) & gold), picked

    base_hit = llm_hit = 0
    detail = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for r, (b, m, picked) in zip(ans, pool.map(work, ans)):
            base_hit += b
            llm_hit += m
            if m != b:
                detail.append(("LLM 救回" if m else "LLM 弄丢", r["id"], r["category"], r["query"][:26], picked[:2]))

    n = len(ans)
    print(f"\n样本 {n} 条 | 候选深度 {args.cands}")
    print(f"  现有 rerank top5     {base_hit}/{n} = {base_hit / n:.3f}")
    print(f"  LLM 重排 top5        {llm_hit}/{n} = {llm_hit / n:.3f}")
    print(f"  差值                 {(llm_hit - base_hit) / n:+.3f}")
    print(f"\n变化明细（{len(detail)} 条）：")
    for tag, gid, cat, q, picked in detail[:40]:
        print(f"  {tag} {gid} [{cat}] {q} -> {picked}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
