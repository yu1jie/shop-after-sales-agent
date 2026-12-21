"""SQLite 访问层。"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Any, Iterable

from . import config

@contextmanager
def connect():
    if not config.DB_PATH.exists():
        raise FileNotFoundError(f"{config.DB_PATH} 不存在，请先运行: python mock/gen_seed.py && python mock/load_mock.py")
    conn = sqlite3.connect(str(config.DB_PATH), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

def rows(sql: str, params: Iterable[Any] = ()) -> list[dict]:
    with connect() as c:
        return [dict(r) for r in c.execute(sql, tuple(params)).fetchall()]

def one(sql: str, params: Iterable[Any] = ()) -> dict | None:
    return (rows(sql, params) or [None])[0]

def execute(sql: str, params: Iterable[Any] = ()) -> int:
    with connect() as c:
        cur = c.execute(sql, tuple(params))
        c.commit()
        return cur.lastrowid
