"""FastAPI 入口：/chat 同步、/chat/stream SSE、/tickets、/reviews。"""
from __future__ import annotations

import asyncio, json, time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import config, db, llm, session
from ..graph import nodes, pipeline
from ..graph.build import run

app = FastAPI(title="Shop After-Sales Agent", version="0.19.0")
_STATIC = Path(__file__).resolve().parents[2] / "static"
if _STATIC.exists():
    app.mount("/static", StaticFiles(directory=_STATIC), name="static")

@app.get("/", include_in_schema=False)
def index():
    if not (page := _STATIC / "index.html").exists():
        raise HTTPException(404, "static/index.html 不存在")
    return FileResponse(page, media_type="text/html")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    session_id: str = ""  # 不传即单轮无状态，避免匿名调用方共用会话串台（§52）
    user_id: str = "anonymous"

class ReviewEdit(BaseModel):
    final_answer: str = Field(min_length=1, max_length=1000)
    diff_type: str = "表述不清"

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm": "online" if llm.available() else "offline", "db": str(db.config.DB_PATH)}

def _summarize(r: dict) -> dict:
    return {
        "answer": r.get("final_answer") or "", "intent": r.get("intent"), "risk_level": r.get("risk_level"),
        "gate": r.get("gate_decision"), "confidence": r.get("confidence"), "confidence_parts": r.get("confidence_parts"),
        "ticket_id": r.get("ticket_id"), "citations": r.get("citations") or [], "model": r.get("model_used"),
        "agent_trace": [{"tool": t["tool"], "ok": t["result"].get("ok")} for t in (r.get("agent_trace") or [])],
    }

def _meta(state: dict, route: str, ttft: float, total: float) -> dict:
    m = {k: v for k, v in _summarize(state).items() if k != "answer"}
    return {**m, "route": route, "ttft_ms": round(ttft, 1), "total_ms": round(total, 1)}

_payload = lambda req: {"raw_input": req.message, "session_id": req.session_id, "user_id": req.user_id}
_sse = lambda obj: f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"
_ORDER_SLOTS = ("order_no", "sku_id", "title", "category", "status", "carrier", "tracking_no", "received_at", "received_days")

def _remember(r: dict) -> None:
    if not r.get("session_id"):
        return
    slots: dict = {}
    if r.get("identity_verified") and (order := r.get("order_ctx")):
        slots["order"] = {**{k: order.get(k) for k in _ORDER_SLOTS}, "phone_tail": r.get("phone_tail")}
    elif r.get("pending_slot"):
        slots["ask"] = r["pending_slot"]
    elif r.get("intent") in nodes.NEED_ORDER_INTENTS:
        slots["ask"] = "order_no"
    session.save(r["session_id"], r.get("normalized") or "", r.get("intent"), slots)

@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    result = run(_payload(req))
    _remember(result)
    return _summarize(result)

@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """SSE：start / delta / replace / meta / [DONE]。"""
    async def gen():
        t0 = time.perf_counter()
        ms = lambda: (time.perf_counter() - t0) * 1000
        state = await asyncio.to_thread(pipeline.run_until_compose, _payload(req))

        if pipeline.has_terminal_answer(state):
            _remember(state)
            route = "clarify" if state.get("handoff_reason") in ("need_product", "rate_uniform") else "handoff"
            yield _sse({"event": "start", "route": route, "gate": state.get("gate_decision"),
                        "risk_level": state.get("risk_level"), "ticket_id": state.get("ticket_id")})
            for ch in state.get("final_answer") or "":
                yield _sse({"delta": ch})
            ttft = ms()
            yield _sse({"meta": _meta(state, route, ttft, ttft)})
            yield "data: [DONE]\n\n"
            return

        yield _sse({"event": "start", "route": "generate", "intent": state.get("intent"), "risk_level": state.get("risk_level")})
        first_ms, model_used = None, nodes.pick_model(state)
        if llm.available():
            buf: list[str] = []
            async for delta in llm.chat_stream(nodes.build_compose_messages(state), model=model_used,
                                               temperature=0.0, max_tokens=config.COMPOSE_MAX_TOKENS):
                first_ms = ms() if first_ms is None else first_ms
                buf.append(delta)
                yield _sse({"delta": delta})
            draft = streamed = "".join(buf).strip()
            if not draft or nodes.looks_cut(draft):  # 空返回或半句截断：模板兜底并用 replace 覆盖
                draft = (await asyncio.to_thread(nodes.compose, state)).get("draft_answer", "")
                model_used = "offline-fallback"
        else:
            draft = streamed = (await asyncio.to_thread(nodes.compose, state)).get("draft_answer", "")
            model_used = "offline-template"
            for ch in draft:
                first_ms = ms() if first_ms is None else first_ms
                yield _sse({"delta": ch})

        final = await asyncio.to_thread(pipeline.finish_after_stream, state, draft, model_used)
        await asyncio.to_thread(_remember, final)
        if (final.get("final_answer") or "") != streamed:
            yield _sse({"event": "replace", "answer": final.get("final_answer") or "",
                        "reason": final.get("handoff_reason"), "gate": final.get("gate_decision")})
        yield _sse({"meta": {**_meta(final, "generate", ms() if first_ms is None else first_ms, ms()), "model": model_used}})
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.get("/tickets")
def tickets(status: str = "open", limit: int = 20) -> list[dict]:
    return db.rows("SELECT * FROM tickets WHERE status = ? ORDER BY created_at DESC LIMIT ?", (status, limit))

@app.get("/reviews")
def reviews(status: str = "pending", limit: int = 20) -> list[dict]:
    rows = db.rows("SELECT * FROM review_queue WHERE status = ? ORDER BY id DESC LIMIT ?", (status, limit))
    for r in rows:
        try:
            r["citations"] = json.loads(r["citations"] or "[]")
        except json.JSONDecodeError:
            r["citations"] = []
    return rows

def _require_review(review_id: int) -> dict:
    if not (row := db.one("SELECT * FROM review_queue WHERE id = ?", (review_id,))):
        raise HTTPException(404, "review not found")
    return row

@app.post("/reviews/{review_id}/edit")
def edit_review(review_id: int, payload: ReviewEdit) -> dict:
    row = _require_review(review_id)
    db.execute("UPDATE review_queue SET status = 'edited', final_answer = ? WHERE id = ?", (payload.final_answer, review_id))
    db.execute("INSERT INTO badcases (query, ai_answer, human_answer, diff_type, created_at) VALUES (?, ?, ?, ?, date('now'))",
               (row["query"], row["draft_answer"], payload.final_answer, payload.diff_type))
    return {"id": review_id, "status": "edited"}

@app.post("/reviews/{review_id}/approve")
def approve_review(review_id: int) -> dict:
    _require_review(review_id)
    db.execute("UPDATE review_queue SET status = 'approved', final_answer = draft_answer WHERE id = ?", (review_id,))
    return {"id": review_id, "status": "approved"}
