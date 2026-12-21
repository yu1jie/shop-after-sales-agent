#!/usr/bin/env python3
"""把 mock/seed.sql 导入本地 SQLite（mock/shop.db）。"""
from __future__ import annotations

import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
SQL_FILE, DB_FILE = HERE / "seed.sql", HERE / "shop.db"

def main() -> None:
    if not SQL_FILE.exists():
        raise SystemExit("seed.sql 不存在，请先运行 python mock/gen_seed.py")
    DB_FILE.unlink(missing_ok=True)
    with sqlite3.connect(DB_FILE) as conn:
        conn.executescript(SQL_FILE.read_text(encoding="utf-8"))
        cur = conn.cursor()
        print(f"created: {DB_FILE}\n")
        for t in ("products", "orders", "return_rules", "tickets", "badcases"):
            print(f"  {t:<14} {cur.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:>4} rows")
        for title, sql, fmt in (
            ("订单状态分布:", "SELECT status, COUNT(*) FROM orders GROUP BY status ORDER BY 2 DESC", lambda r: f"  {r[0]:<14} {r[1]:>4}"),
            ("售后时间窗覆盖（按签收距今天数）:",
             "SELECT CASE WHEN received_at IS NULL THEN '未签收' WHEN julianday(date('2026-11-25')) - julianday(received_at) <= 7 THEN '0-7天' "
             "WHEN julianday(date('2026-11-25')) - julianday(received_at) <= 15 THEN '8-15天' ELSE '15天以上' END AS b, COUNT(*) FROM orders GROUP BY b ORDER BY 2 DESC",
             lambda r: f"  {r[0]:<14} {r[1]:>4}"),
            ("示例订单:", "SELECT order_no, sku_id, status, amount_cents, received_at FROM orders LIMIT 3", lambda r: f"   {tuple(r)}"),
            ("退货规则:", "SELECT rule_id, reason_type, category, window_days, shipping_payer FROM return_rules", lambda r: f"   {tuple(r)}"),
        ):
            print(f"\n{title}")
            for r in cur.execute(sql):
                print(fmt(r))
    print("\nOK. 运行 app 时把 SHOP_DB 指向这个文件即可。")

if __name__ == "__main__":
    main()
