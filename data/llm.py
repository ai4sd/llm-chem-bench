#!/usr/bin/env python3
"""Batch chat completion for the two prep scripts that need a language model.

Two backends, same signature:

* **vLLM** (default) -- loads the weights locally. This is what produced the
  released data, and it is the only practical option for the millions of prompts
  the Nemotron filter needs. Needs the `gpu` extra.
* **OpenAI-compatible endpoint** (`--base-url`) -- any server speaking the chat
  completions API. Convenient for small runs and for models you cannot host.

The models used for the released data are named at each call site. They are
open-weight models on Hugging Face and have to be obtained separately; nothing
in this repository downloads or contains them.
"""

from typing import List, Optional, Sequence

from loguru import logger

# Sampling settings from the generation pipeline that produced the released data.
TEMPERATURE = 0.6
TOP_P = 0.8
MAX_TOKENS = 4096


def generate_vllm(
    prompts: Sequence[str],
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
) -> List[str]:
    """Run all prompts through a locally loaded vLLM engine."""

    from vllm import LLM, SamplingParams

    engine = LLM(
        model=model,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    sampling = SamplingParams(
        temperature=temperature, top_p=top_p, max_tokens=max_tokens
    )

    conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
    outputs = engine.chat(conversations, sampling)
    return [output.outputs[0].text for output in outputs]


def generate_endpoint(
    prompts: Sequence[str],
    model: str,
    base_url: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> List[str]:
    """Run all prompts through an OpenAI-compatible chat endpoint, one at a time."""

    import os

    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "none"))

    completions = []
    for index, prompt in enumerate(prompts, start=1):
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        completions.append(response.choices[0].message.content or "")
        if index % 100 == 0:
            logger.info(f"{index}/{len(prompts)} completions")

    return completions


def generate(
    prompts: Sequence[str],
    model: str,
    base_url: Optional[str] = None,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P,
    max_tokens: int = MAX_TOKENS,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.75,
) -> List[str]:
    """Complete every prompt, in order, with whichever backend is configured."""

    if not prompts:
        return []

    logger.info(
        f"Generating {len(prompts)} completions with {model} "
        f"({'endpoint ' + base_url if base_url else 'local vLLM'})"
    )

    if base_url:
        return generate_endpoint(
            prompts, model, base_url, temperature, top_p, max_tokens
        )
    return generate_vllm(
        prompts,
        model,
        temperature,
        top_p,
        max_tokens,
        tensor_parallel_size,
        gpu_memory_utilization,
    )
