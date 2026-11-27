"""LLM 封装。

设计要点：
    没有配置 API Key 时进入「离线模式」，chat() 返回空字符串，
    由各节点走规则/模板兜底 —— 保证 clone 下来就能跑通全链路，
    不因为没充钱而卡在第一步。
"""
from __future__ import annotations

import json
from typing import Any

from . import config


def available() -> bool:
    # 必须三者齐全：缺 base_url 时绝不能退回 OpenAI 默认地址，
    # 否则会把第三方 key 误发到 api.openai.com
    return bool(config.LLM_API_KEY and config.LLM_MODEL and config.LLM_BASE_URL)


_CLIENT = None


def _get_client():
    """复用客户端，避免每次调用都重建连接、重做 TLS 握手。"""
    global _CLIENT
    if _CLIENT is None:
        from openai import OpenAI

        _CLIENT = OpenAI(
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL or None,
            timeout=config.LLM_TIMEOUT_SECONDS,
        )
    return _CLIENT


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

    extra_body = None if config.LLM_ENABLE_THINKING else {"enable_thinking": False}
    resp = client.chat.completions.create(
        model=model or config.LLM_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=extra_body,
    )
    return (resp.choices[0].message.content or "").strip()


_ASYNC_CLIENT = None


def _get_async_client():
    """异步客户端独立缓存：流式接口不能占用同步客户端，否则会把事件循环堵死。"""
    global _ASYNC_CLIENT
    if _ASYNC_CLIENT is None:
        from openai import AsyncOpenAI

        _ASYNC_CLIENT = AsyncOpenAI(
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL or None,
            timeout=config.LLM_TIMEOUT_SECONDS,
        )
    return _ASYNC_CLIENT


async def chat_stream(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 320,
):
    """逐 token 产出，供 SSE 直推。

    离线模式（未配 Key）直接返回，不产出任何 token，
    由调用方回落到模板拼装 —— 保证没 Key 也能跑通。
    """
    if not available():
        return
    client = _get_async_client()
    extra_body = None if config.LLM_ENABLE_THINKING else {"enable_thinking": False}
    stream = await client.chat.completions.create(
        model=model or config.LLM_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
        extra_body=extra_body,
    )
    async for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def chat_json(messages: list[dict[str, str]], **kwargs: Any) -> dict | None:
    raw = chat(messages, **kwargs)
    if not raw:
        return None
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None
