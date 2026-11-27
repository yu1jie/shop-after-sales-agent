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


def chat_json(messages: list[dict[str, str]], **kwargs: Any) -> dict | None:
    raw = chat(messages, **kwargs)
    if not raw:
        return None
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None
