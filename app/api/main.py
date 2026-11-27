"""FastAPI 入口。

    GET  /health              健康检查 + 当前是否离线模式
    POST /chat                同步问答
    POST /chat/stream         SSE 流式
    GET  /tickets             工单列表
    GET  /reviews             审核队列（闸门拦下的草稿）
    POST /reviews/{id}/edit   人工修改后回写
    POST /reviews/{id}/approve 直接通过
"""
from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .. import db, llm
from ..graph.build import run

app = FastAPI(title="Shop After-Sales Agent", version="0.1.0")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    session_id: str = "default"
    user_id: str = "anonymous"


class ReviewEdit(BaseModel):
    final_answer: str = Field(min_length=1, max_length=1000)
    diff_type: str = "表述不清"


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "llm": "online" if llm.available() else "offline",
        "db": str(db.config.DB_PATH),
    }


def _summarize(result: dict) -> dict:
    return {
        "answer": result.get("final_answer") or "",
        "intent": result.get("intent"),
        "risk_level": result.get("risk_level"),
        "gate": result.get("gate_decision"),
        "confidence": result.get("confidence"),
        "confidence_parts": result.get("confidence_parts"),
        "ticket_id": result.get("ticket_id"),
        "citations": result.get("citations") or [],
        "model": result.get("model_used"),
        "agent_trace": [
            {"tool": t["tool"], "ok": t["result"].get("ok")} for t in (result.get("agent_trace") or [])
        ],
    }


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    result = run({
        "raw_input": req.message,
        "session_id": req.session_id,
        "user_id": req.user_id,
    })
    return _summarize(result)


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    def gen():
        result = run({
            "raw_input": req.message,
            "session_id": req.session_id,
            "user_id": req.user_id,
        })
        text = result.get("final_answer") or ""
        for ch in text:
            yield f"data: {json.dumps({'delta': ch}, ensure_ascii=False)}\n\n"
        meta = _summarize(result)
        meta.pop("answer", None)
        yield f"data: {json.dumps({'meta': meta}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/tickets")
def tickets(status: str = "open", limit: int = 20) -> list[dict]:
    return db.rows(
        "SELECT * FROM tickets WHERE status = ? ORDER BY created_at DESC LIMIT ?",
        (status, limit),
    )


@app.get("/reviews")
def reviews(status: str = "pending", limit: int = 20) -> list[dict]:
    rows = db.rows(
        "SELECT * FROM review_queue WHERE status = ? ORDER BY id DESC LIMIT ?",
        (status, limit),
    )
    for r in rows:
        try:
            r["citations"] = json.loads(r["citations"] or "[]")
        except json.JSONDecodeError:
            r["citations"] = []
    return rows


@app.post("/reviews/{review_id}/edit")
def edit_review(review_id: int, payload: ReviewEdit) -> dict:
    row = db.one("SELECT * FROM review_queue WHERE id = ?", (review_id,))
    if not row:
        raise HTTPException(404, "review not found")

    db.execute(
        "UPDATE review_queue SET status = 'edited', final_answer = ? WHERE id = ?",
        (payload.final_answer, review_id),
    )
    # 回流：原答案 vs 人工答案入 badcase，第 5 周用来做失败分析
    db.execute(
        """INSERT INTO badcases (query, ai_answer, human_answer, diff_type, created_at)
           VALUES (?, ?, ?, ?, date('now'))""",
        (row["query"], row["draft_answer"], payload.final_answer, payload.diff_type),
    )
    return {"id": review_id, "status": "edited"}


@app.post("/reviews/{review_id}/approve")
def approve_review(review_id: int) -> dict:
    row = db.one("SELECT * FROM review_queue WHERE id = ?", (review_id,))
    if not row:
        raise HTTPException(404, "review not found")
    db.execute("UPDATE review_queue SET status = 'approved', final_answer = draft_answer WHERE id = ?", (review_id,))
    return {"id": review_id, "status": "approved"}
