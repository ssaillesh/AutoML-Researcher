from __future__ import annotations

import logging
import os
from typing import Any

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional at import time
    OpenAI = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


MODEL_NAME = "nvidia/nemotron-3-super-120b-a12b"


def _build_client() -> Any:
    if OpenAI is None:
        return None

    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        return None

    return OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=api_key)


def ask_llm(prompt: str) -> str:
    """Call Nemotron-3 for agent reasoning decisions.

    If the API key or dependency is unavailable, return a deterministic fallback
    response so local execution can continue.
    """
    client = _build_client()
    if client is None:
        api_key = os.getenv("NVIDIA_API_KEY")
        if not api_key:
            logger.warning("NVIDIA_API_KEY not set. Install openai package to enable LLM.")
        else:
            logger.warning("OpenAI package not installed. Cannot use NVIDIA API.")
        return (
            "LLM unavailable (set NVIDIA_API_KEY and install openai). "
            "Using deterministic local strategy."
        )

    logger.info("✓ Using NVIDIA Nemotron-3 API for reasoning")
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        top_p=0.95,
        max_tokens=1024,
        extra_body={
            "chat_template_kwargs": {"enable_thinking": True},
            "reasoning_budget": 4096,
        },
    )
    return completion.choices[0].message.content or ""
