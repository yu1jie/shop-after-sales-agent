#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 mock/seed.sql 导入本地 SQLite（mock/shop.db）。

不需要 Docker、不需要 Postgres，克隆下来就能跑通工具层。

用法:
    python mock/load_mock.py
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
SQL_FILE = HERE / "seed.sql"
DB_FILE = HERE / "shop.db"


def main() -> None:
    if not SQL_FILE.exists():
        raise SystemExit("seed.sql 不存在，请先运行 python mock/gen_seed.py")

    if DB_FILE.exists():
        DB_FILE.unlink()

    sql = SQL_FILE.read_text(encoding="utf-8")
    conn = sqlite3.connect(DB_FILE)
    conn.executescript(sql)
    conn.commit()

    cur = conn.cursor()
    print(f"created: {DB_FILE}\n")

    for table in ("products", "orders", "return_rules", "tickets", "badcases"):
        n = cur.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table:<14} {n:>4} rows")

    print("\n订单状态分布:")
    for status, n in cur.execute(
        "SELECT status, COUNT(*) FROM orders GROUP BY status ORDER BY 2 DESC"
    ):
        print(f"  {status:<14} {n:>4}")

    print("\n售后时间窗覆盖（按签收距今天数）:")
    rows = cur.execute(
        """SELECT
             CASE
               WHEN received_at IS NULL THEN '未签收'
               WHEN julianday(date('2026-11-25')) - julianday(received_at) <= 7  THEN '0-7天'
               WHEN julianday(date('2026-11-25')) - julianday(received_at) <= 15 THEN '8-15天'
               ELSE '15天以上'
             END AS bucket,
             COUNT(*)
           FROM orders GROUP BY bucket ORDER BY 2 DESC"""
    ).fetchall()
    for bucket, n in rows:
        print(f"  {bucket:<14} {n:>4}")

    print("\n示例订单:")
    for r in cur.execute(
        "SELECT order_no, sku_id, status, amount_cents, received_at FROM orders LIMIT 3"
    ):
        print("  ", tuple(r))

    print("\n退货规则:")
    for r in cur.execute(
        "SELECT rule_id, reason_type, category, window_days, shipping_payer FROM return_rules"
    ):
        print("  ", tuple(r))

    conn.close()
    print("\nOK. 运行 app 时把 SHOP_DB 指向这个文件即可。")


if __name__ == "__main__":
    main()
