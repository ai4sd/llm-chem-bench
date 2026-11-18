"""Text benchmarks: ChemBench (official repo wrapper).

MMLU / MMLU-Pro used to run here via lm_eval; they now score from local parquet
through the standard parquet pipeline (see ``evaluators.multiple_choice``), so
only ChemBench remains framework-driven. Heavy imports stay lazy so the harness
imports without chembench installed.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from typing import Dict, Optional

from loguru import logger

# Stable alias the OpenAI server advertises and ChemBench/LiteLLM address the
# model by. A short name avoids LiteLLM choking on raw checkpoint paths (its
# model-info lookup fails on unmapped path-like names).
SERVED_MODEL_NAME = "chembench-model"


# ---------------------------------------------------------------------------
# vLLM OpenAI-compatible server (ChemBench drives the model over HTTP via LiteLLM)
# ---------------------------------------------------------------------------
def _register_litellm_model(litellm_model: str) -> None:
    """Register the model in LiteLLM's cost map so ``get_model_info`` resolves.

    Without this, LiteLLM's model-info lookup raises "This model isn't mapped
    yet" for a local checkpoint served through the OpenAI provider. A minimal
    entry (openai provider, generous context) is enough; costs are irrelevant.
    """
    try:
        import litellm

        litellm.register_model({
            litellm_model: {
                "max_tokens": 8192,
                "max_input_tokens": 32768,
                "max_output_tokens": 8192,
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            }
        })
        logger.info(f"[chembench] registered {litellm_model!r} in litellm cost map")
    except Exception as exc:  # non-fatal: lookup only affects cost accounting
        logger.warning(f"[chembench] could not register model in litellm: {exc}")


@contextlib.contextmanager
def _vllm_openai_server(
    config,
    served_model_name: str = SERVED_MODEL_NAME,
    host: str = "127.0.0.1",
    port: int = 8000,
    startup_timeout: float = 600.0,
):
    """Launch ``vllm serve`` for the model under test, yield its base_url, tear down.

    ChemBench calls the model through LiteLLM's OpenAI client, so the model must
    be served over HTTP. If ``config.vllm.openai_base_url`` is set we assume the
    server is externally managed and skip launching one.
    """
    external = getattr(config.vllm, "openai_base_url", None)
    if external:
        logger.info(f"[chembench] using externally-managed vLLM server at {external}")
        yield external
        return

    vc = config.vllm
    cmd = [
        "vllm",
        "serve",
        vc.model,
        "--served-model-name",
        served_model_name,
        "--host",
        host,
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(vc.tensor_parallel_size),
        "--gpu-memory-utilization",
        str(vc.gpu_memory_utilization),
        "--dtype",
        vc.dtype,
    ]
    if vc.trust_remote_code:
        cmd += ["--trust-remote-code"]
    # Models whose tokenizer ships no chat_template (e.g. ChemLLM, ChemDFM) make
    # vLLM's chat endpoint 400 under transformers>=4.44; supply one explicitly.
    # vLLM accepts either a file path or the literal template here.
    if vc.chat_template:
        cmd += ["--chat-template", vc.chat_template]
    # RoPE scaling lives under hf_overrides in vLLM 0.10 (the standalone
    # --rope-scaling flag was removed); serialize the same dict build_llm uses.
    if vc.rope_scaling:
        import json

        cmd += ["--hf-overrides", json.dumps({"rope_scaling": vc.rope_scaling})]

    base_url = f"http://{host}:{port}/v1"
    logger.info(f"[chembench] starting vLLM server: {' '.join(cmd)}")
    # New process group so we can signal the whole vLLM tree (it spawns workers).
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        _wait_for_server(base_url, proc, timeout=startup_timeout)
        yield base_url
    finally:
        logger.info("[chembench] shutting down vLLM server")
        _terminate_group(proc)


def _served_max_model_len(base_url: str) -> Optional[int]:
    """The context length the running server actually enforces, from ``/models``.

    vLLM's OpenAI ``/v1/models`` card carries ``max_model_len``. Reading it here
    is the only way to clamp correctly against an *externally-managed* server
    (the evaluate-only flow), whose context the harness config doesn't know.
    Returns None if unreachable or the field is absent.
    """
    import json

    try:
        with urllib.request.urlopen(f"{base_url}/models", timeout=10) as resp:
            data = json.loads(resp.read()).get("data") or []
        lens = [m["max_model_len"] for m in data if m.get("max_model_len")]
        return min(lens) if lens else None
    except (
        urllib.error.URLError,
        ConnectionError,
        OSError,
        ValueError,
        KeyError,
    ) as exc:
        logger.warning(f"[chembench] could not read served max_model_len: {exc}")
        return None


def _wait_for_server(base_url: str, proc: subprocess.Popen, timeout: float) -> None:
    """Poll ``/models`` until the server answers, the process dies, or we time out."""
    deadline = time.monotonic() + timeout
    url = f"{base_url}/models"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"vLLM server exited early (code {proc.returncode}) before becoming ready"
            )
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    logger.info(f"[chembench] vLLM server ready at {base_url}")
                    return
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(2.0)
    _terminate_group(proc)
    raise TimeoutError(f"vLLM server did not become ready within {timeout:.0f}s")


def _terminate_group(proc: subprocess.Popen) -> None:
    """SIGTERM the server's process group, escalating to SIGKILL if it lingers."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=30)
    except (ProcessLookupError, PermissionError):
        pass
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)


def _harden_chembench_mcq_parsing() -> None:
    """Stop one unparseable answer from aborting the whole ChemBench run.

    chembench 0.3.0's ``prepare_mcq_answer`` does ``response = llm_extractor.extract(...)``
    then ``response["content"]`` with no None-guard. Reasoning models often emit a
    truncated think-trace with no ``[ANSWER]X[/ANSWER]`` tag; the regex misses, the
    LLM-extractor fallback returns None, and ``response["content"]`` raises
    ``TypeError`` -- killing the entire bench mid-topic.

    ``prepare_mcq_answer`` is called by bare name inside ``prompter.py``, so patching
    the module attribute makes the internal call pick up our wrapper. On such a
    failure we return "" (an empty answer scores 0 but stays in the denominator),
    which is the correct verdict for a response that never produced a parseable answer.
    """
    try:
        import chembench.prompter as cp
    except ImportError:
        return
    if getattr(cp.prepare_mcq_answer, "_lcb_hardened", False):
        return
    _orig = cp.prepare_mcq_answer

    def _safe(*args, **kwargs):
        try:
            return _orig(*args, **kwargs)
        except (TypeError, KeyError) as exc:
            logger.warning(
                f"[chembench] MCQ answer unparseable ({exc}); scoring as no-answer"
            )
            return ""

    _safe._lcb_hardened = True
    cp.prepare_mcq_answer = _safe


# ---------------------------------------------------------------------------
# ChemBench (official repo wrapper)
# ---------------------------------------------------------------------------
def _limit_chembench_registry(registry, max_samples: int) -> None:
    """Deterministically trim a ChemBench TaskRegistry to ``max_samples`` questions.

    ChemBench has no built-in limit; the only lever is the topic dict on the
    registry. We walk topics in their stored (deterministic) order, keep whole
    topics until the budget is spent, truncate the topic that straddles it, and
    drop the rest - so a given max_samples always yields the same questions.
    """
    remaining = max_samples
    kept = {}
    for topic in registry.get_all_topics():
        if remaining <= 0:
            break
        tq = registry.get_topic(topic)
        if len(tq.tasks) > remaining:
            tq.tasks = tq.tasks[:remaining]
        remaining -= len(tq.tasks)
        kept[topic] = tq
    registry.topics = kept
    logger.info(
        f"[chembench] capped to {max_samples} questions across {len(kept)} topic(s)"
    )


def evaluate_chembench(
    config, openai_base_url: Optional[str] = None
) -> Dict[str, float]:
    """Run the official ChemBench suite against the model under test.

    ChemBench (lamalab-org/chembench) drives models through LiteLLM over an
    OpenAI-compatible endpoint. We launch a ``vllm serve`` process for the model,
    wait until it is ready, run the benchmark, then tear the server down. Pass
    ``openai_base_url`` (or set ``config.vllm.openai_base_url``) to point at an
    already-running server instead of launching one.
    """
    try:
        from chembench.evaluate import ChemBenchmark
        from chembench.prompter import PrompterBuilder
    except ImportError as exc:  # pragma: no cover - external dependency
        raise ImportError(
            "chembench is not installed. Install the official repo "
            "(`pip install chembench`); see README for details."
        ) from exc

    _harden_chembench_mcq_parsing()  # a None extractor result must not abort the run

    # If we launch the server we control its advertised name (SERVED_MODEL_NAME);
    # an external server is addressed by whatever it serves (the model path).
    external = bool(openai_base_url or getattr(config.vllm, "openai_base_url", None))
    served_name = config.vllm.model if external else SERVED_MODEL_NAME
    litellm_model = f"openai/{served_name}"
    _register_litellm_model(litellm_model)

    # vLLM's OpenAI server needs no auth, but litellm's openai client refuses to
    # send a request without *some* credential. ChemBench forwards model_kwargs
    # straight into litellm.completion(model=..., **model_kwargs), so a dummy
    # api_key there satisfies the check; the env var is a belt-and-suspenders
    # fallback for litellm's own credential resolution.
    api_key = os.environ.get("OPENAI_API_KEY") or "EMPTY"
    os.environ.setdefault("OPENAI_API_KEY", api_key)

    server_ctx = (
        contextlib.nullcontext(openai_base_url)
        if openai_base_url
        else _vllm_openai_server(config, served_model_name=served_name)
    )
    with server_ctx as base_url:
        logger.info(f"[chembench] evaluating {litellm_model!r} via {base_url}")
        # Clamp so max_tokens + prompt fits the served context. Context-limited
        # models (aya-8b / ChemDFM at 8192) otherwise reject the request with
        # "max_tokens too large" when max_tokens == max_model_len. Prefer the
        # context the *server* reports (authoritative for an external server the
        # harness config knows nothing about); fall back to the config clamp.
        from ..config import PROMPT_RESERVE_TOKENS, effective_max_tokens

        gen_max_tokens = effective_max_tokens(config)
        served_ctx = _served_max_model_len(base_url)
        if (
            served_ctx is not None
            and served_ctx - PROMPT_RESERVE_TOKENS < gen_max_tokens
        ):
            gen_max_tokens = max(256, served_ctx - PROMPT_RESERVE_TOKENS)
            logger.info(
                f"[chembench] clamped max_tokens to {gen_max_tokens} "
                f"(served context {served_ctx})"
            )
        prompter = PrompterBuilder.from_model_object(
            model=litellm_model,
            model_kwargs={
                "api_base": base_url,
                "api_key": api_key,
                "temperature": config.sampling.temperature,
                "max_tokens": gen_max_tokens,
            },
        )
        # The answer-parsing fallback (LLMExtractor, hit when the regex misses an
        # [ANSWER] tag) ignores model_kwargs and defaults to max_tokens=8192 ==
        # context, so on 8192-ctx models (aya-8b / ChemDFM) every extraction call
        # overflows and aborts the run. Clamp it to the same fit-the-context value.
        prompter.llm_extractor.max_tokens = gen_max_tokens
        # report_dir doubles as the resume store: ChemBenchmark persists a
        # state pickle there and skips questions already completed in this or a
        # sibling run dir, so pointing at an existing dir continues the run.
        benchmark = ChemBenchmark.from_huggingface(
            report_dir=config.output_dir / "chembench"
        )
        if config.max_samples is not None:
            _limit_chembench_registry(benchmark.registry, config.max_samples)
        results = benchmark.bench(prompter)

    # ChemBenchmark has no aggregation method; each report stores its per-question
    # metric at results[i]["results"][0]["metrics"]["all_correct"]. A refusal yields
    # empty metrics -> 0. The mean matches chembench's own `overall_score`.
    all_correct = [
        (item.get("results") or [{}])[0].get("metrics", {}).get("all_correct", 0)
        for item in results
    ]
    score = float(sum(all_correct) / len(all_correct)) if all_correct else 0.0
    logger.info(f"[chembench] fraction_correct={score}")
    return {"fraction_correct": score, "n_samples": len(results)}
