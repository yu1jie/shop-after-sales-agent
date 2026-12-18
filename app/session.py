"""多轮会话槽位：只存「上一轮问了什么、验证过哪笔订单、缺哪个参数」。

存 SQLite：进程重启后追问仍接得上，也方便直接查库看状态。
"""
from __future__ import annotations

import json

from . import db

_DDL = """CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    query      TEXT NOT NULL,
    intent     TEXT,
    slots      TEXT,
    updated_at TEXT NOT NULL DEFAULT (datetime('now')))"""
_ready = False

def _ensure() -> None:
    global _ready
    if not _ready:
        db.execute(_DDL)
        _ready = True

def load(session_id: str) -> dict:
    if not session_id:
        return {}
    _ensure()
    row = db.one("SELECT query, intent, slots FROM sessions WHERE session_id = ?", (session_id,))
    if not row:
        return {}
    return {"query": row["query"], "intent": row["intent"],
            **(json.loads(row["slots"] or "{}"))}

def save(session_id: str, query: str, intent: str | None, slots: dict) -> None:
    if not session_id:
        return
    _ensure()
    db.execute(
        """INSERT INTO sessions (session_id, query, intent, slots, updated_at)
           VALUES (?, ?, ?, ?, datetime('now'))
           ON CONFLICT(session_id) DO UPDATE SET
             query = excluded.query, intent = excluded.intent,
             slots = excluded.slots, updated_at = excluded.updated_at""",
        (session_id, query, intent, json.dumps(slots, ensure_ascii=False)),
    )