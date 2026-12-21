"""FastAPI 入口：/chat 同步、/chat/stream SSE、/tickets、/reviews。"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import config, db, llm, session
from ..graph import nodes, pipeline
from ..graph.build import run

app = FastAPI(title="Shop After-Sales Agent", version="0.1.0")

_ROOT = Path(__file__).resolve().parents[2]
_STATIC = _ROOT / "static"
if _STATIC.exists():
    app.mount("/static", StaticFiles(directory=_STATIC), name="static")

@app.get("/", include_in_schema=False)
def index():
    page = _STATIC / "index.html"
    if not page.exists():
        raise HTTPException(404, "static/index.html 不存在")
    return FileResponse(page, media_type="text/html")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    # 不传就不存会话（单轮无状态）：避免多个匿名调用方共用 "default" 互相串台
    session_id: str = ""
    user_id: str = "anonymous"

class ReviewEdit(BaseModel):
    final_answer: str = Field(min_length=1, max_length=1000)
    diff_type: str = "表述不清"

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm": "online" if llm.available() else "offline",
            "db": str(db.config.DB_PATH)}

def _summarize(result: dict) -> dict:
    return {
        "answer": result.get("final_answer") or "", "intent": result.get("intent"),
        "risk_level": result.get("risk_level"), "gate": result.get("gate_decision"),
        "confidence": result.get("confidence"), "confidence_parts": result.get("confidence_parts"),
        "ticket_id": result.get("ticket_id"), "citations": result.get("citations") or [],
        "model": result.get("model_used"),
        "agent_trace": [{"tool": t["tool"], "ok": t["result"].get("ok")}
                        for t in (result.get("agent_trace") or [])],
    }

def _meta(state: dict, route: str, ttft: float, total: float) -> dict:
    meta = _summarize(state)
    meta.pop("answer", None)
    meta["route"] = route
    meta["ttft_ms"] = round(ttft, 1)
    meta["total_ms"] = round(total, 1)
    return meta

def _payload(req: ChatRequest) -> dict:
    return {"raw_input": req.message, "session_id": req.session_id, "user_id": req.user_id}

_ORDER_SLOTS = ("order_no", "sku_id", "title", "category", "status", "carrier",
                "tracking_no", "received_at", "received_days")

def _remember(result: dict) -> None:
    """把本轮问题与已验证订单写回会话，下一轮追问才接得上。"""
    if not result.get("session_id"):
        return
    slots: dict = {}
    if result.get("identity_verified") and (order := result.get("order_ctx")):
        slots["order"] = {**{k: order.get(k) for k in _ORDER_SLOTS},
                          "phone_tail": result.get("phone_tail")}
    elif result.get("pending_slot"):
        slots["ask"] = result["pending_slot"]
    elif result.get("intent") in nodes.NEED_ORDER_INTENTS:
        # 答完/被拦但没验证订单：下一轮很可能就是来补订单号的
        slots["ask"] = "order_no"
    session.save(result["session_id"], result.get("normalized") or "",
                 result.get("intent"), slots)

@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    result = run(_payload(req))
    _remember(result)
    return _summarize(result)

def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """SSE：start / delta / replace / meta / [DONE]。"""

    async def gen():
        t0 = time.perf_counter()
        state = await asyncio.to_thread(pipeline.run_until_compose, _payload(req))

        if pipeline.has_terminal_answer(state):
            _remember(state)
            # 追问不是转人工，前端按 route 决定角标
            terminal_route = (
                "clarify" if state.get("handoff_reason") in ("need_product", "rate_uniform") else "handoff"
            )
            yield _sse({"event": "start", "route": terminal_route,
                        "gate": state.get("gate_decision"), "risk_level": state.get("risk_level"),
                        "ticket_id": state.get("ticket_id")})
            for ch in state.get("final_answer") or "":
                yield _sse({"delta": ch})
            ttft = (time.perf_counter() - t0) * 1000
            yield _sse({"meta": _meta(state, terminal_route, ttft, ttft)})
            yield "data: [DONE]\n\n"
            return

        yield _sse({"event": "start", "route": "generate", "intent": state.get("intent"),
                    "risk_level": state.get("risk_level")})

        first_token_ms = None
        draft, streamed = "", ""
        model_used = nodes.pick_model(state)

        if llm.available():
            buffer: list[str] = []
            async for delta in llm.chat_stream(
                nodes.build_compose_messages(state), model=model_used,
                temperature=0.0, max_tokens=config.COMPOSE_MAX_TOKENS
            ):
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - t0) * 1000
                buffer.append(delta)
                yield _sse({"delta": delta})
            draft = streamed = "".join(buffer).strip()
            if not draft:  # 模型空返回，回落模板
                draft = (await asyncio.to_thread(nodes.compose, state)).get("draft_answer", "")
                model_used = "offline-fallback"
            elif nodes.looks_cut(draft):  # 流到一半断了：补一份完整答案，用 replace 覆盖气泡
                draft = (await asyncio.to_thread(nodes.compose, state)).get("draft_answer", "")
                model_used = "offline-fallback"
        else:
            draft = (await asyncio.to_thread(nodes.compose, state)).get("draft_answer", "")
            model_used = "offline-template"
            for ch in draft:
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - t0) * 1000
                yield _sse({"delta": ch})
            streamed = draft

        if first_token_ms is None:
            first_token_ms = (time.perf_counter() - t0) * 1000

        # 后置闸门：流已发出，不通过只能发 replace 整段替换
        final = await asyncio.to_thread(pipeline.finish_after_stream, state, draft, model_used)
        await asyncio.to_thread(_remember, final)
        if (final.get("final_answer") or "") != streamed:
            yield _sse({"event": "replace", "answer": final.get("final_answer") or "",
                        "reason": final.get("handoff_reason"), "gate": final.get("gate_decision")})

        meta = _meta(final, "generate", first_token_ms, (time.perf_counter() - t0) * 1000)
        meta["model"] = model_used
        yield _sse({"meta": meta})
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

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
    # 回流：原答案 vs 人工答案入 badcase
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
