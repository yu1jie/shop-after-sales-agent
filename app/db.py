"""SQLite 访问层。初版用标准库，生产环境换 asyncpg / SQLAlchemy 只改这一层。"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Any, Iterable

from . import config


@contextmanager
def connect():
    if not config.DB_PATH.exists():
        raise FileNotFoundError(
            f"{config.DB_PATH} 不存在，请先运行: python mock/gen_seed.py && python mock/load_mock.py"
        )
    conn = sqlite3.connect(str(config.DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def rows(sql: str, params: Iterable[Any] = ()) -> list[dict]:
    with connect() as conn:
        cur = conn.execute(sql, tuple(params))
        return [dict(r) for r in cur.fetchall()]


def one(sql: str, params: Iterable[Any] = ()) -> dict | None:
    result = rows(sql, params)
    return result[0] if result else None


def execute(sql: str, params: Iterable[Any] = ()) -> int:
    with connect() as conn:
        cur = conn.execute(sql, tuple(params))
        conn.commit()
        return cur.lastrowid
