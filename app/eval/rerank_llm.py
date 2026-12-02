"""LLM 重排实验：验证「top20 -> top5」的排序损失能不能靠大模型补回来。

背景（v0.8 实测）：
    BM25 + 同义词扩展 在 top20 上召回 0.964，但 top5 只有 0.764。
    正确文档已经在候选池里，只是排在第 6~20 名被截掉了。
    本脚本让 mimo-flash 从 top20 里挑 5 条，看 Recall@5 能到多少。

用法：
    python -m app.eval.rerank_llm            # 全量 140 条
    python -m app.eval.rerank_llm --limit 30  # 抽样快速验证

注意：这是**离线评测实验**，不接进线上链路。
      LLM 重排每次多 2~4 秒，客服场景不能接受，只用来标定「排序天花板」。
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
    lines = []
    for i, d in enumerate(docs, 1):
        text = (d.get("text") or "").replace("\n", " ")[:snippet]
        lines.append(f"[{i}] {d['chunk_id']} | {d.get('title', '')} | {text}")
    return "\n".join(lines)


def _llm_rerank(query: str, docs: list[dict]) -> list[str]:
    msg = [{"role": "user", "content": PROMPT.format(
        query=query, n=len(docs), cands=_format_cands(docs))}]
    # max_tokens 不能给小：mimo-flash 即使关掉 thinking，也会在内部消耗约 270 个
    # 推理 token（实测 completion_tokens 299、正文只占 30）。给 300 会被截成空串。
    out = llm.chat_json(msg, model=config.LLM_MODEL_SMALL, max_tokens=600)
    if not out:
        return []
    ids = out.get("top5") or out.get("ids") or []
    valid = {d["chunk_id"] for d in docs}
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

    base_hit = llm_hit = 0
    detail = []

    def work(r: dict) -> tuple[bool, bool, list[str]]:
        q = r["query"] + " " + expand_query(r["query"])
        cands = hybrid_search(q, top_k=config.TOP_K_RETRIEVE, intent=r.get("intent"))
        cands = rerank(q, cands, top_k=args.cands)
        gold = set(r["expected_docs"])

        base5 = [d["chunk_id"] for d in cands[:5]]
        picked = _llm_rerank(r["query"], cands) or base5  # 解析失败就回退词面重排，模拟线上兜底
        return bool(set(base5) & gold), bool(set(picked) & gold), picked

    with ThreadPoolExecutor(max_workers=4) as pool:
        for r, (b, m, picked) in zip(ans, pool.map(work, ans)):
            base_hit += b
            llm_hit += m
            if m and not b:
                detail.append(("LLM 救回", r["id"], r["category"], r["query"][:26], picked[:2]))
            elif b and not m:
                detail.append(("LLM 弄丢", r["id"], r["category"], r["query"][:26], picked[:2]))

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
