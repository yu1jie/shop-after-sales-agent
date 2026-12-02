"""知识入库：把商品库和人工维护的政策文档切成 chunk。

用法:
    python -m app.ingestion.chunk      # 生成 data/chunks.jsonl

分片原则（对应方案第 3 节）：
    政策类：一条规则一个 chunk，不按字数硬切，避免把「15 天 + 运费卖家承担」切断；
    商品类：一 SKU 一 chunk，字段化拼接；
    FAQ  ：一问一答成对。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from app import config, db

RAW_DIR = config.ROOT / "data" / "raw"
OUT_FILE = config.CHUNK_FILE

CLAUSE_RE = re.compile(r"^\s*(?:第[一二三四五六七八九十百]+[条章节]|\d+[、.．]|[一二三四五六七八九十]+[、.．])")


def split_policy(text: str) -> list[str]:
    """按空行切块，并把不带编号的续行并回上一块。"""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    merged: list[str] = []
    for b in blocks:
        if merged and not CLAUSE_RE.match(b):
            merged[-1] += "\n" + b
        else:
            merged.append(b)
    return [b for b in merged if len(b) >= 15]


def policy_chunks() -> list[dict]:
    chunks: list[dict] = []
    if not RAW_DIR.exists():
        return chunks

    for path in sorted(RAW_DIR.glob("policy_*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip() if text.startswith("#") else path.stem
        for i, block in enumerate(split_policy(text), start=1):
            chunks.append({
                "chunk_id": f"{path.stem}-{i:03d}",
                "doc_type": "policy",
                "title": title,
                "text": block,
                "metadata": {"source": path.name, "category": path.stem.replace("policy_", "")},
            })
    return chunks


def faq_chunks() -> list[dict]:
    """解析 data/raw/faq.md，格式为 Q: / A: 交替。"""
    path = RAW_DIR / "faq.md"
    if not path.exists():
        return []

    pairs: list[tuple[str, str]] = []
    q = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Q:"):
            q = line[2:].strip()
        elif line.startswith("A:") and q:
            pairs.append((q, line[2:].strip()))
            q = None

    return [
        {
            "chunk_id": f"faq-{i:03d}",
            "doc_type": "faq",
            "title": question,
            "text": f"问：{question}\n答：{answer}",
            "metadata": {"question": question},
        }
        for i, (question, answer) in enumerate(pairs, start=1)
    ]


def product_chunks() -> list[dict]:
    rows = db.rows("SELECT * FROM products ORDER BY sku_id")
    chunks = []
    for r in rows:
        keys = r.keys()
        # 发票属性是商品级主数据（v0.11 新增）：能不能开专票、开几个点。
        # 老库没有这两列时按「可开 13%」兜底，避免重跑索引直接崩。
        special = r["invoice_special"] if "invoice_special" in keys else 1
        rate = r["tax_rate"] if "tax_rate" in keys else 13
        note = (r["invoice_note"] if "invoice_note" in keys else "") or ""
        if special:
            invoice = f"可开增值税专用发票，税率 {rate}%"
        else:
            invoice = "仅支持电子普通发票，不可开增值税专用发票"
            if note:
                invoice += f"（{note}）"

        text = "\n".join([
            f"商品：{r['title']}（{r['sku_id']}）",
            f"类目：{r['category']}",
            f"材质：{r['material'] or '—'}",
            f"尺码：{r['size_chart'] or '—'}",
            f"洗涤保养：{r['care'] or '—'}",
            f"价格：{r['price_cents'] / 100:.2f} 元",
            f"库存：{r['stock']}",
            f"发票：{invoice}",
            f"售后说明：{r['after_sale_note'] or '—'}",
        ])
        chunks.append({
            "chunk_id": f"sku-{r['sku_id']}",
            "doc_type": "product",
            "title": r["title"],
            "text": text,
            "metadata": {
                "sku_id": r["sku_id"],
                "category": r["category"],
                "price_cents": r["price_cents"],
                "invoice_special": special,
                "tax_rate": rate,
            },
        })
    return chunks


def main() -> None:
    chunks = policy_chunks() + faq_chunks() + product_chunks()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    from collections import Counter
    dist = Counter(c["doc_type"] for c in chunks)
    print(f"written: {OUT_FILE}  total={len(chunks)}  {dict(dist)}")
    avg = sum(len(c["text"]) for c in chunks) / max(len(chunks), 1)
    print(f"avg chunk length: {avg:.0f} chars")


if __name__ == "__main__":
    main()
