"""Shared Tinker sampling & rendering helpers for Inkling-2-Mini."""

from __future__ import annotations

import asyncio
import os
from typing import Any

import tinker
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

DEFAULT_BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_TOKENIZER_MODEL = "thinkingmachines/Inkling-2-Mini"
DEFAULT_RENDERER = "tml_v0"


def get_inkling_renderer(tokenizer_model: str = DEFAULT_TOKENIZER_MODEL):
    tok = get_tokenizer(tokenizer_model)
    return renderers.get_renderer(DEFAULT_RENDERER, tok)


def extract_text_and_thinking(parsed_msg: dict[str, Any]) -> tuple[str, str]:
    """Extract (final_text, thinking_text) from a tml_v0 parsed assistant message."""
    content = parsed_msg.get("content", "")
    if isinstance(content, str):
        return content.strip(), ""
    text_parts: list[str] = []
    think_parts: list[str] = []
    for part in content:
        if isinstance(part, dict):
            ptype = part.get("type")
            if ptype == "text":
                text_parts.append(part.get("text", ""))
            elif ptype == "thinking":
                think_parts.append(part.get("thinking", ""))
    return "\n".join(text_parts).strip(), "\n".join(think_parts).strip()


def create_sampling_client(
    model_path: str | None = None,
    base_model: str = DEFAULT_BASE_MODEL,
) -> tinker.SamplingClient:
    """Create a Tinker SamplingClient for either a base model or a trained LoRA checkpoint."""
    sc = tinker.ServiceClient()
    if model_path:
        return sc.create_sampling_client(model_path=model_path)
    return sc.create_sampling_client(base_model=base_model)


async def sample_batch_async(
    sampling_client: tinker.SamplingClient,
    renderer: Any,
    conversations: list[list[dict[str, str]]],
    *,
    effort: float = 0.25,
    max_tokens: int = 3200,
    temperature: float = 0.7,
    num_samples: int = 1,
    max_concurrency: int = 16,
) -> list[list[dict[str, Any]]]:
    """Sample completions concurrently from Tinker for a batch of conversations."""
    sem = asyncio.Semaphore(max_concurrency)
    stop_seqs = renderer.get_stop_sequences()
    params = types.SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        stop=stop_seqs,
    )

    async def _one(msgs: list[dict[str, str]]) -> list[dict[str, Any]]:
        prompt = renderer.build_generation_prompt(msgs, effort=effort)
        async with sem:
            resp = await sampling_client.sample_async(
                prompt=prompt,
                num_samples=num_samples,
                sampling_params=params,
            )
        outs: list[dict[str, Any]] = []
        for seq in resp.sequences:
            parsed, status = renderer.parse_response(seq.tokens)
            text, thinking = extract_text_and_thinking(parsed)
            outs.append(
                {
                    "text": text,
                    "thinking": thinking,
                    "status": str(status),
                    "num_tokens": len(seq.tokens),
                }
            )
        return outs

    return await asyncio.gather(*[_one(c) for c in conversations])
