"""LLM 封装（OpenAI 兼容）。未配 key 时进入离线模式：chat 返回空串、流不产出 token。"""
from __future__ import annotations

import json
from typing import Any

from . import config

_CLIENT = None
_ASYNC_CLIENT = None

def available() -> bool:
    # 三者缺一不可：缺 base_url 时不能退回 OpenAI 默认地址
    return bool(config.LLM_API_KEY and config.LLM_MODEL and config.LLM_BASE_URL)

def _make_client(async_: bool = False):
    from openai import AsyncOpenAI, OpenAI

    return (AsyncOpenAI if async_ else OpenAI)(
        api_key=config.LLM_API_KEY,
        base_url=config.LLM_BASE_URL or None,
        timeout=config.LLM_TIMEOUT_SECONDS,
    )

def _get_client():
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = _make_client()
    return _CLIENT

def _get_async_client():
    global _ASYNC_CLIENT
    if _ASYNC_CLIENT is None:
        _ASYNC_CLIENT = _make_client(async_=True)
    return _ASYNC_CLIENT

def _extra_body() -> dict | None:
    return None if config.LLM_ENABLE_THINKING else {"enable_thinking": False}

def chat(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> str:
    if not available():
        return ""
    try:
        client = _get_client()
    except ImportError:
        return ""
    resp = client.chat.completions.create(
        model=model or config.LLM_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=_extra_body(),
    )
    return (resp.choices[0].message.content or "").strip()

async def chat_stream(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 320,
):
    if not available():
        return
    client = _get_async_client()
    stream = await client.chat.completions.create(
        model=model or config.LLM_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
        extra_body=_extra_body(),
    )
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content

def chat_json(messages: list[dict[str, str]], **kwargs: Any) -> dict | None:
    raw = chat(messages, **kwargs)
    if not raw:
        return None
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None
