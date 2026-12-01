"""Small retrying chat client for the supplied offline mock and optional live mode."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import mock_llm
import requests

BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
RECOVERED_RATE_LIMITS = 0
LAST_FINISH_REASON: str | None = None


def reset_client_metrics() -> None:
    """Reset client counters before an independent reproducible run."""
    global RECOVERED_RATE_LIMITS, LAST_FINISH_REASON
    RECOVERED_RATE_LIMITS = 0
    LAST_FINISH_REASON = None


def _normalise_messages(messages: list[Any]) -> list[dict[str, str]]:
    """Convert LangChain messages or role/content dictionaries to API dictionaries."""
    normalised = []
    role_map = {"human": "user", "ai": "assistant"}
    for message in messages:
        if isinstance(message, dict):
            role, content = message["role"], message["content"]
        else:
            role, content = message.type, message.content
        normalised.append({"role": role_map.get(role, role), "content": str(content)})
    return normalised


def call_llm(messages: list[Any], temperature: float = 0.0, max_tokens: int = 300) -> str:
    """Call the offline mock by default, retry 429s up to three times, and return response text."""
    global RECOVERED_RATE_LIMITS, LAST_FINISH_REASON
    payload = {"model": MODEL, "messages": _normalise_messages(messages),
               "temperature": temperature, "max_tokens": max_tokens}
    mode = os.getenv("LLM_MODE", "mock").lower()
    headers = {"Authorization": "Bearer " + (os.getenv("LLM_API_KEY", "offline-mock-token") if mode == "live" else "offline-mock-token"),
               "Content-Type": "application/json"}
    endpoint = os.getenv("LLM_URL", mock_llm.URL)
    for retry_number in range(4):
        if mode == "live":
            response = requests.post(endpoint, headers=headers, json=payload, timeout=30)
        else:
            response = mock_llm.post(endpoint, headers=headers, json=payload)
        if response.status_code == 429:
            if retry_number == 3:
                raise RuntimeError("Chat API remained rate limited after 3 retries.")
            RECOVERED_RATE_LIMITS += 1
            time.sleep(BASE_DELAY * (2 ** retry_number))
            continue
        if response.status_code != 200:
            raise RuntimeError(f"Chat API returned HTTP {response.status_code}: {response.text}")
        body = response.json()
        LAST_FINISH_REASON = body["choices"][0].get("finish_reason", "stop")
        if LAST_FINISH_REASON == "length":
            logging.warning("Chat response reached max_tokens and was truncated (finish_reason=length).")
        return body["choices"][0]["message"]["content"]
    raise RuntimeError("Chat API call ended without a response.")
