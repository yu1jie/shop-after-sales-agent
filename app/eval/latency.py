"""端到端延迟实测：先起服务，再 python -m app.eval.latency --n 20"""
from __future__ import annotations

import argparse, json, time
import httpx
from .run_eval import FULL, load_items

def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    o = sorted(values)
    return o[max(0, min(len(o) - 1, int(round((p / 100) * (len(o) - 1)))))]

def run_one(client: httpx.Client, message: str) -> tuple[float, float, str]:
    t0, first, gate = time.perf_counter(), None, "-"
    with client.stream("POST", "/chat/stream", json={"message": message}) as resp:
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            if (raw := line[6:]) == "[DONE]":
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    ttfts, totals, gates = [], [], []
    with httpx.Client(base_url=args.base, timeout=90) as client:
        run_one(client, "7天无理由怎么算时间")  # 预热
        for it in [i for i in load_items(FULL) if not i["should_refuse"]][:args.n]:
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
