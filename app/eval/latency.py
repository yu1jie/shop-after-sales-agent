"""端到端延迟实测：打真实 HTTP 接口，读 SSE 的时间戳。

用法（先起服务）：
    python -m uvicorn app.api.main:app --port 8000
    python -m app.eval.latency --n 20

输出：
    TTFT（首 token）与整段完成的 P50 / P95 / 最大值
为什么要单独测：
    run_eval 是离线确定性的，测的是检索与闸门质量；
    延迟必须走真实模型和真实网络，两者不能混在一张表里。
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import httpx


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round((p / 100) * (len(ordered) - 1)))))
    return ordered[k]


def run_one(client: httpx.Client, message: str) -> tuple[float, float, str]:
    t0 = time.perf_counter()
    first = None
    gate = "-"
    with client.stream("POST", "/chat/stream", json={"message": message}) as resp:
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            raw = line[6:]
            if raw == "[DONE]":
                break
            try:
                evt = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if "delta" in evt and first is None:
                first = (time.perf_counter() - t0) * 1000
            if "meta" in evt:
                gate = evt["meta"].get("gate", "-")
    total = (time.perf_counter() - t0) * 1000
    return (first if first is not None else total), total, gate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    items = [json.loads(l) for l in
             open("app/eval/golden_set.jsonl", encoding="utf-8").read().splitlines() if l.strip()]
    # 只取可回答样本：拒答类不调模型，混进来会把 P50 拉低，失去意义
    answerable = [i for i in items if not i["should_refuse"]][: args.n]

    ttfts, totals, gates = [], [], []
    with httpx.Client(base_url=args.base, timeout=90) as client:
        # 先打一条预热，排除 TLS 握手与模型冷启动
        run_one(client, "7天无理由怎么算时间")
        for it in answerable:
            ttft, total, gate = run_one(client, it["query"])
            ttfts.append(ttft)
            totals.append(total)
            gates.append(gate)
            print(f"  {it['id']} {it['query'][:24]:<26} ttft={ttft:7.0f}ms total={total:7.0f}ms gate={gate}")

    print(f"\nn={len(ttfts)}  gate=pass {(gates or ['']).count('pass')}")
    print(f"  首 token   P50={percentile(ttfts,50):.0f}ms  P95={percentile(ttfts,95):.0f}ms  max={max(ttfts):.0f}ms")
    print(f"  整段完成   P50={percentile(totals,50):.0f}ms  P95={percentile(totals,95):.0f}ms  max={max(totals):.0f}ms")


if __name__ == "__main__":
    main()
