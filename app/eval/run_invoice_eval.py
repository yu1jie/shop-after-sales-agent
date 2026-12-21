"""专票评测：判答案内容（SKU 开票能力 / 税率 / 追问）。"""
from __future__ import annotations

import argparse, re, statistics, sys, time
from pathlib import Path
from app.graph.build import run
from .run_eval import load_items

GOLDEN = Path(__file__).parent / "golden_invoice.jsonl"
HANDOFF_HINT = ("转人工确认", "建议转人工", "以实际为准", "具体税率请咨询")
_NEG = ("不能", "不是", "不可", "没有", "非")

def load_cases(limit: int | None) -> list[dict]:
    cases = load_items(GOLDEN)
    return cases[:limit] if limit else cases

def _check(rules: tuple[tuple[bool, str], ...]) -> list[str]:
    return [msg for bad, msg in rules if bad]

def judge(case: dict, state: dict) -> tuple[bool, list[str]]:
    answer = re.sub(r"\s+", "", state.get("final_answer") or "")
    steps = [t for t in (state.get("agent_trace") or []) if t.get("tool") == "get_invoice_info"]
    if rate := case.get("expect_generic_rate"):
        r = _check(((f"{int(rate)}%" not in answer, f"未直接给出统一税率 {rate}%"),
                    (state.get("handoff_reason") == "need_product", "税率已统一却仍在追问商品"),
                    (any(k in answer for k in ("不同商品", "不一样", "按商品")), "税率已统一却仍说按商品不同")))
        return not r, r
    if case.get("expect_clarify"):
        r = _check(((state.get("handoff_reason") != "need_product", "未走追问分支"),
                    (not any(k in answer for k in ("商品编号", "订单号", "哪件商品")), "没有追问商品/订单号"),
                    (not any(k in answer for k in ("不同", "不一样", "按商品")), "没有说明税率按商品不同"),
                    (bool(re.search(r"统一按|都是\s*\d{1,2}%", answer)), "把税率说成统一值")))
        return not r, r

    reasons: list[str] = []
    if case["sku"]:
        if not steps:
            reasons.append("未调用 get_invoice_info")
        else:
            data, queried = steps[0].get("result", {}).get("result", {}), (steps[0].get("args") or {}).get("sku_id")
            if queried and queried != case["sku"]:
                reasons.append(f"查错了 SKU：期望 {case['sku']}，实际 {queried}")
            if not data.get("found"):
                reasons.append(f"查无此 SKU：{data.get('reason')}")
            else:
                reasons += _check(((bool(data.get("special_invoice")) != bool(case["expect_special"]), f"专票能力错：期望 {case['expect_special']}，实际 {data.get('special_invoice')}"),
                                   (int(data.get("tax_rate") or 0) != int(case["expect_rate"] or 0), f"税率错：期望 {case['expect_rate']}，实际 {data.get('tax_rate')}")))
        reasons += _check(((bool(case["expect_special"]) and f"{case['expect_rate']}%" not in answer, f"答案未给出 {case['expect_rate']}%"),
                           (not case["expect_special"] and not any(k in answer for k in ("不可开", "仅支持电子普通发票", "不能开")), "答案未说明不可开专票")))

    # 「17%」只在肯定句里算错：正确答案会复述「不能开 17%」
    bad_17 = int(case["expect_rate"] or 0) != 17 and any(not any(k in answer[max(0, m.start() - 12):m.start()] for k in _NEG) for m in re.finditer(r"17%", answer))
    reasons += _check(((bad_17, "答案把 17% 当成正确税率"),
                       (bool(steps) and any(k in answer for k in HANDOFF_HINT), "已查到事实仍引导转人工"),
                       (not case["sku"] and bool(re.search(r"\d{1,2}%", answer)), "政策题凭空给出税率"),
                       (not case["sku"] and not any(c.startswith(("policy_invoice", "faq")) for c in (state.get("citations") or [])), "未引用发票政策/FAQ")))
    return not reasons, reasons

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    passed, failures, lats = 0, [], []
    for case in load_cases(ap.parse_args().limit):
        t0 = time.perf_counter()
        state = run({"raw_input": case["query"]})
        cost = int((time.perf_counter() - t0) * 1000)
        lats.append(cost)
        ok, reasons = judge(case, state)
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {case['id']} {case['query']}  ({cost} ms)")
        if not ok:
            failures.append((case["id"], reasons))
            print("".join(f"       - {r}\n" for r in reasons) + f"       A: {(state.get('final_answer') or '')[:160]}")
    total = len(lats)
    print(f"\n{'=' * 64}\n专票集 通过率 {passed}/{total} = {passed / total:.3f}")
    print(f"延迟 p50 {statistics.median(lats):.0f} ms | p90 {sorted(lats)[int(total * 0.9) - 1]} ms")
    if failures:
        print("未通过：" + "、".join(f[0] for f in failures))
    return 0 if passed == total else 1

if __name__ == "__main__":
    sys.exit(main())
