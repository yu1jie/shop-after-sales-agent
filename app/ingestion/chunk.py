"""知识入库：政策文档、FAQ 与商品库切成 chunk（输出 data/chunks.jsonl）。"""
from __future__ import annotations

import json, re
from collections import Counter
from app import config, db

RAW_DIR, OUT_FILE = config.ROOT / "data" / "raw", config.CHUNK_FILE
CLAUSE_RE = re.compile(r"^\s*(?:第[一二三四五六七八九十百]+[条章节]|\d+[、.．]|[一二三四五六七八九十]+[、.．])")

def split_policy(text: str) -> list[str]:
    merged: list[str] = []
    for b in (b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()):
        if merged and not CLAUSE_RE.match(b):
            merged[-1] += "\n" + b
        else:
            merged.append(b)
    return [b for b in merged if len(b) >= 15]

def policy_chunks() -> list[dict]:
    if not RAW_DIR.exists():
        return []
    chunks = []
    for path in sorted(RAW_DIR.glob("policy_*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip() if text.startswith("#") else path.stem
        cat = path.stem.replace("policy_", "")
        chunks.extend({"chunk_id": f"{path.stem}-{i:03d}", "doc_type": "policy", "title": title, "text": b,
                       "metadata": {"source": path.name, "category": cat}} for i, b in enumerate(split_policy(text), 1))
    return chunks

def faq_chunks() -> list[dict]:
    if not (path := RAW_DIR / "faq.md").exists():
        return []
    pairs, q = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Q:"):
            q = line[2:].strip()
        elif line.startswith("A:") and q:
            pairs.append((q, line[2:].strip()))
            q = None
    return [{"chunk_id": f"faq-{i:03d}", "doc_type": "faq", "title": q, "text": f"问：{q}\n答：{a}",
             "metadata": {"question": q}} for i, (q, a) in enumerate(pairs, 1)]

def product_chunks() -> list[dict]:
    chunks = []
    for r in db.rows("SELECT * FROM products ORDER BY sku_id"):
        special, rate, note = r.get("invoice_special", 1), r.get("tax_rate", 13), r.get("invoice_note") or ""
        inv = (f"可开增值税专用发票，税率 {rate}%" if special else
               "仅支持电子普通发票，不可开增值税专用发票" + (f"（{note}）" if note else ""))
        text = "\n".join((f"商品：{r['title']}（{r['sku_id']}）", f"类目：{r['category']}", f"材质：{r['material'] or '—'}",
                          f"尺码：{r['size_chart'] or '—'}", f"洗涤保养：{r['care'] or '—'}", f"价格：{r['price_cents'] / 100:.2f} 元",
                          f"库存：{r['stock']}", f"发票：{inv}", f"售后说明：{r['after_sale_note'] or '—'}"))
        chunks.append({"chunk_id": f"sku-{r['sku_id']}", "doc_type": "product", "title": r["title"], "text": text,
                       "metadata": {"sku_id": r["sku_id"], "category": r["category"], "price_cents": r["price_cents"],
                                    "invoice_special": special, "tax_rate": rate}})
    return chunks

def main() -> None:
    chunks = policy_chunks() + faq_chunks() + product_chunks()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n", encoding="utf-8")
    print(f"written: {OUT_FILE}  total={len(chunks)}  {dict(Counter(c['doc_type'] for c in chunks))}")
    print(f"avg chunk length: {sum(len(c['text']) for c in chunks) / max(len(chunks), 1):.0f} chars")

if __name__ == "__main__":
    main()
