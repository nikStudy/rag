"""Optional Groq, Tavily, and LangSmith integrations for the RAG workshop."""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable, Iterable
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()


def _api_key(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not configured")
    return value


def _post_json(url: str, payload: dict[str, Any], *, api_key: str, timeout: int = 30) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def groq_chat(
    messages: Iterable[dict[str, Any]],
    *,
    model: str = "llama-3.3-70b-versatile",
    temperature: float = 0.1,
) -> str:
    """Send a synthetic text prompt to Groq and return the assistant text."""
    result = _post_json(
        "https://api.groq.com/openai/v1/chat/completions",
        {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
        },
        api_key=_api_key("GROQ_API_KEY"),
    )
    return result["choices"][0]["message"]["content"]


def groq_vision_chat(prompt: str, image_url: str, *, model: str = "meta-llama/llama-4-scout-17b-16e-instruct") -> str:
    """Use Groq's vision-compatible chat API with an explicitly supplied image URL."""
    result = _post_json(
        "https://api.groq.com/openai/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
        },
        api_key=_api_key("GROQ_API_KEY"),
    )
    return result["choices"][0]["message"]["content"]


def tavily_search(query: str, *, max_results: int = 3) -> dict[str, Any]:
    """Search the web through Tavily for agentic and live-evidence exercises."""
    return _post_json(
        "https://api.tavily.com/search",
        {
            "query": query,
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": False,
        },
        api_key=_api_key("TAVILY_API_KEY"),
    )


def langsmith_tracing_enabled() -> bool:
    return bool(os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY"))


def traceable(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Apply LangSmith tracing when available; otherwise return a transparent wrapper."""
    try:
        from langsmith import traceable as langsmith_traceable
    except ImportError:
        def identity(function: Callable[..., Any]) -> Callable[..., Any]:
            return function
        return identity

    return langsmith_traceable(name=name)
