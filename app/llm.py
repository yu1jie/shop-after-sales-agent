"""LLM 封装（OpenAI 兼容）；未配 key 时进入离线模式。"""
from __future__ import annotations

import json, logging
from typing import Any

from . import config

_LOG = logging.getLogger(__name__)
_CLIENTS: dict[bool, Any] = {}

def available() -> bool:
    # 三者缺一不可：缺 base_url 时不能退回 OpenAI 默认地址
    return bool(config.LLM_API_KEY and config.LLM_MODEL and config.LLM_BASE_URL)

def _client(async_: bool = False):
    if async_ not in _CLIENTS:
        from openai import AsyncOpenAI, OpenAI
        _CLIENTS[async_] = (AsyncOpenAI if async_ else OpenAI)(
            api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL or None, timeout=config.LLM_TIMEOUT_SECONDS
        )
    return _CLIENTS[async_]

def _req(messages: list[dict[str, str]], model: str | None, temperature: float, max_tokens: int, **extra) -> dict:
    return dict(
        model=model or config.LLM_MODEL, messages=messages, temperature=temperature, max_tokens=max_tokens,
        extra_body=None if config.LLM_ENABLE_THINKING else {"enable_thinking": False}, **extra,
    )

def chat(messages: list[dict[str, str]], model: str | None = None, temperature: float = 0.0, max_tokens: int = 512) -> str:
    if not available():
        return ""
    try:
        resp = _client().chat.completions.create(**_req(messages, model, temperature, max_tokens))
        return (resp.choices[0].message.content or "").strip()
    except Exception as exc:  # 超时/5xx/限流/缺依赖均回落模板，不把 500 抛给用户（§57）
        _LOG.warning("llm chat failed: %s", exc)
        return ""

async def chat_stream(messages: list[dict[str, str]], model: str | None = None, temperature: float = 0.0, max_tokens: int = 320):
    if not available():
        return
    try:
        stream = await _client(True).chat.completions.create(**_req(messages, model, temperature, max_tokens, stream=True))
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except Exception as exc:
        _LOG.warning("llm stream failed: %s", exc)

def chat_json(messages: list[dict[str, str]], **kwargs: Any) -> dict | None:
    raw = chat(messages, **kwargs).removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(raw) if raw else None
    except json.JSONDecodeError:
        return None
