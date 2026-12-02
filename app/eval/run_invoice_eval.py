# -*- coding: utf-8 -*-
"""专票评测：验证「按商品回答开票能力」这条链路。

和主集 run_eval.py 的区别：
    主集量的是**检索**（Recall@5 / 引用命中），适合 68 篇政策语料；
    专票题的答案是**库里的一行事实**（这个 SKU 能不能开、几个点），
    检索分再高也可能答错税率，所以这里直接判**答案内容**。

判据（每条独立记 pass/fail）：
    1. 带 SKU 的题：必须调用 get_invoice_info，且返回的 special/rate 与期望一致；
    2. 答案必须出现正确税率（可开）或「不可开专票/仅支持电子普通发票」（不可开）；
    3. 答案不得出现错误的 17% 税率；
    4. 已查到事实时，答案不得再让用户「转人工确认税率」；
    5. 不带 SKU 的政策题：不得凭空给出具体税率（这类问题答案是流程，不是数字）。

用法：
    python -m app.eval.run_invoice_eval
    python -m app.eval.run_invoice_eval --limit 5
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

from app.graph.build import run

GOLDEN = Path(__file__).parent / "golden_invoice.jsonl"
HANDOFF_HINT = ("转人工确认", "建议转人工", "以实际为准", "具体税率请咨询")


def load_cases(limit: int | None) -> list[dict]:
    cases = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    return cases[:limit] if limit else cases


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def judge(case: dict, state: dict) -> tuple[bool, list[str]]:
    answer = _squash(state.get("final_answer") or "")
    trace = state.get("agent_trace") or []
    invoice_steps = [t for t in trace if t.get("tool") == "get_invoice_info"]
    reasons: list[str] = []

    # 税率全店统一时：直接给税率，不许再追问商品，也不许说「按商品不同」。
    if case.get("expect_generic_rate"):
        rate = int(case["expect_generic_rate"])
        if f"{rate}%" not in answer:
            reasons.append(f"未直接给出统一税率 {rate}%")
        if state.get("handoff_reason") == "need_product":
            reasons.append("税率已统一却仍在追问商品")
        if any(k in answer for k in ("不同商品", "不一样", "按商品")):
            reasons.append("税率已统一却仍说按商品不同")
        return (not reasons), reasons

    # 只问税率、没给商品的题：正确行为是追问，不是给一个通用税率。
    if case.get("expect_clarify"):
        if state.get("handoff_reason") != "need_product":
            reasons.append("未走追问分支")
        if not any(k in answer for k in ("商品编号", "订单号", "哪件商品")):
            reasons.append("没有追问商品/订单号")
        if not any(k in answer for k in ("不同", "不一样", "按商品")):
            reasons.append("没有说明税率按商品不同")
        if re.search(r"统一按|都是\s*\d{1,2}%", answer):
            reasons.append("把税率说成统一值")
        return (not reasons), reasons

    if case["sku"]:
        if not invoice_steps:
            reasons.append("未调用 get_invoice_info")
        else:
            step = invoice_steps[0]
            data = step.get("result", {}).get("result", {})
            queried = (step.get("args") or {}).get("sku_id")
            if queried and queried != case["sku"]:
                reasons.append(f"查错了 SKU：期望 {case['sku']}，实际 {queried}")
            if not data.get("found"):
                reasons.append(f"查无此 SKU：{data.get('reason')}")
            else:
                if bool(data.get("special_invoice")) != bool(case["expect_special"]):
                    reasons.append(
                        f"专票能力错：期望 {case['expect_special']}，实际 {data.get('special_invoice')}"
                    )
                if int(data.get("tax_rate") or 0) != int(case["expect_rate"] or 0):
                    reasons.append(f"税率错：期望 {case['expect_rate']}，实际 {data.get('tax_rate')}")

        if case["expect_special"]:
            if f"{case['expect_rate']}%" not in answer:
                reasons.append(f"答案未给出 {case['expect_rate']}%")
        else:
            if not any(k in answer for k in ("不可开", "仅支持电子普通发票", "不能开")):
                reasons.append("答案未说明不可开专票")

    # 「17%」只在**肯定句**里算错：用户问「能开 17 个点吗」，
    # 正确答案就是「不能开 17%，是 9%」——把这种否定句判成错会冤枉模型。
    if int(case["expect_rate"] or 0) != 17:
        for m in re.finditer(r"17%", answer):
            prefix = answer[max(0, m.start() - 12):m.start()]
            if not any(k in prefix for k in ("不能", "不是", "不可", "没有", "非")):
                reasons.append("答案把 17% 当成正确税率")
                break

    if invoice_steps and any(k in answer for k in HANDOFF_HINT):
        reasons.append("已查到事实仍引导转人工")

    if not case["sku"]:
        if re.search(r"\d{1,2}%", answer):
            reasons.append("政策题凭空给出税率")
        cited = set(state.get("citations") or [])
        if not any(c.startswith("policy_invoice") or c.startswith("faq") for c in cited):
            reasons.append("未引用发票政策/FAQ")

    return (not reasons), reasons


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cases = load_cases(args.limit)
    passed = 0
    latencies: list[int] = []
    failures: list[tuple[str, list[str]]] = []

    for case in cases:
        t0 = time.perf_counter()
        state = run({"raw_input": case["query"]})
        cost = int((time.perf_counter() - t0) * 1000)
        latencies.append(cost)

        ok, reasons = judge(case, state)
        passed += 1 if ok else 0
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {case['id']} {case['query']}  ({cost} ms)")
        if not ok:
            failures.append((case["id"], reasons))
            for r in reasons:
                print(f"       - {r}")
            print(f"       A: {(state.get('final_answer') or '')[:160]}")

    total = len(cases)
    p50 = statistics.median(latencies) if latencies else 0
    print("\n" + "=" * 64)
    print(f"专票集 通过率 {passed}/{total} = {passed / total:.3f}")
    print(f"延迟 p50 {p50:.0f} ms | p90 {sorted(latencies)[int(len(latencies) * 0.9) - 1]} ms")
    if failures:
        print("未通过：" + "、".join(f[0] for f in failures))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
