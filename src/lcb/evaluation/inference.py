"""vLLM chat inference over the parquet benchmarks.

Text benchmarks (MMLU / MMLU-Pro / ChemBench) are driven by their own
frameworks (see :mod:`lcb.evaluation.evaluators.chembench`); this module handles the
parquet-backed tasks whose prompts live in the ``messages`` column.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

from .config import HarnessConfig
from .data import load_benchmark, sanitize_messages, subsample


def build_llm(config: HarnessConfig):
    """Instantiate a vLLM engine from the harness config (lazy import)."""
    from vllm import LLM

    vc = config.vllm
    kwargs = dict(
        model=vc.model,
        tensor_parallel_size=vc.tensor_parallel_size,
        data_parallel_size=vc.data_parallel_size,
        gpu_memory_utilization=vc.gpu_memory_utilization,
        max_num_seqs=vc.max_num_seqs,
        trust_remote_code=vc.trust_remote_code,
        enforce_eager=vc.enforce_eager,
        dtype=vc.dtype,
    )
    if vc.max_model_len is not None:
        kwargs["max_model_len"] = vc.max_model_len
    if vc.rope_scaling:
        kwargs["hf_overrides"] = {"rope_scaling": vc.rope_scaling}
    logger.info(f"Loading vLLM model {vc.model!r} (tp={vc.tensor_parallel_size})")
    return LLM(**kwargs)


def _sampling_params(llm, config: HarnessConfig, n: int = 1):
    from .config import effective_max_tokens

    sp = llm.get_default_sampling_params()
    sp.max_tokens = effective_max_tokens(config)  # fit output within max_model_len
    if sp.max_tokens < config.sampling.max_tokens:
        logger.warning(
            f"max_tokens capped {config.sampling.max_tokens}->{sp.max_tokens} to fit "
            f"max_model_len={config.vllm.max_model_len} (leaves room for the prompt)."
        )
    sp.temperature = config.sampling.temperature
    sp.top_p = config.sampling.top_p
    sp.n = n
    # pass@k needs diverse samples; temp=0 makes all n identical.
    if n > 1 and sp.temperature == 0.0:
        sp.temperature = 0.7
        logger.warning(
            f"num_samples={n} with temperature=0 yields identical samples; "
            f"bumping temperature to {sp.temperature} for pass@k."
        )
    if config.sampling.seed is not None:
        sp.seed = config.sampling.seed
    return sp


def run_chat(
    llm, messages: List[List[dict]], config: HarnessConfig, n: int = 1
) -> List[List[str]]:
    """Run vLLM chat on a batch of message lists.

    Returns one list of ``n`` completions per prompt (length 1 when ``n == 1``).
    ``enable_thinking`` is forwarded to the chat template so reasoning models
    emit their traces (later stripped by :func:`lcb.evaluation.smiles.clean_trace`).
    """
    sampling_params = _sampling_params(llm, config, n)
    chat_template_kwargs = {"enable_thinking": config.sampling.enable_thinking}
    outputs = llm.chat(
        messages=messages,
        sampling_params=sampling_params,
        add_generation_prompt=config.sampling.add_generation_prompt,
        chat_template=_chat_template(config.vllm.chat_template),
        chat_template_kwargs=chat_template_kwargs,
        use_tqdm=True,
    )
    return [[c.text for c in o.outputs] for o in outputs]


def _chat_template(value: Optional[str]) -> Optional[str]:
    """Resolve the chat-template config to a Jinja string (or None).

    A value pointing at an existing file is read; otherwise it's treated as an
    inline template. None passes through so vLLM uses the tokenizer's own.
    """
    if not value:
        return None
    p = Path(value)
    return p.read_text() if p.is_file() else value


def infer_benchmark(llm, path: Path, config: HarnessConfig) -> Path:
    """Run inference over one parquet benchmark and write an inference jsonl.

    Output columns: every original column plus ``inference`` (raw model text).
    Returns the path to ``inference_<benchmark>.jsonl``.

    Resumable: rows are generated in the deterministic subsample order and
    flushed every ``config.checkpoint_every`` rows. If the jsonl already exists
    (e.g. a killed run), the completed rows are counted and generation resumes
    after them, so pointing the harness at a partially-populated output dir
    continues rather than restarts.
    """
    df = load_benchmark(path, spec=None)
    spec = df.attrs["spec"]
    df = subsample(df, config.max_samples, seed=config.subsample_seed).copy()
    # Data-parallel shard: take a strided slice so N processes cover disjoint rows.
    # Strided (not contiguous) keeps each shard's mix representative and balanced.
    if config.num_shards > 1:
        df = df.iloc[config.shard_index :: config.num_shards].copy()
    n_rows = len(df)

    # pass@k only applies to the SMILES tasks; other benchmarks sample once.
    from .config import TaskType

    pass_at_k_types = {TaskType.NMR, TaskType.REACTION_FORWARD, TaskType.REACTION_RETRO}
    n = config.sampling.num_samples if spec.task_type in pass_at_k_types else 1

    config.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = _shard_path(config.output_dir, spec.name, config)

    done = _completed_rows(out_path)
    if done >= n_rows:
        logger.info(
            f"[infer] {spec.name}: {done}/{n_rows} rows already present, skipping"
        )
        return out_path
    if done:
        logger.info(f"[infer] {spec.name}: resuming from row {done}/{n_rows}")
    else:
        logger.info(f"[infer] {spec.name}: {n_rows} rows from {path.name}")

    messages = [sanitize_messages(m) for m in df["messages"].tolist()]
    # A model SFT'd on a rigid template (e.g. ChemDFM) gets its native prompt
    # format, which takes precedence over the generic answer instruction (they
    # conflict). Otherwise, structure tasks get the answer instruction to nudge
    # non-native baselines to emit a parseable <smiles>.
    from .prompts import detect_prompt_format

    _STRUCTURE = {
        TaskType.NMR,
        TaskType.REACTION_FORWARD,
        TaskType.REACTION_RETRO,
        TaskType.MOLECULAR_DESIGN,
    }
    formatter = detect_prompt_format(config.vllm.model)
    task_fmt = formatter.get(spec.task_type) if formatter else None
    if task_fmt is not None:
        logger.info(
            f"[infer] {spec.name}: native prompt format for {config.vllm.model!r}"
        )
        messages = [_reformat_last_user(m, task_fmt) for m in messages]
    elif config.answer_instruction and spec.task_type in _STRUCTURE:
        messages = [_with_instruction(m, config.answer_instruction) for m in messages]
    chunk = max(1, config.checkpoint_every)
    with out_path.open("a") as fh:
        for start in range(done, n_rows, chunk):
            stop = min(start + chunk, n_rows)
            samples = run_chat(llm, messages[start:stop], config, n=n)
            batch = df.iloc[start:stop].copy()
            batch["inferences"] = samples  # list of completions per row
            batch["inference"] = [s[0] for s in samples]  # back-compat: first sample
            for record in batch.to_dict(orient="records"):
                fh.write(json.dumps(_to_jsonable(record)) + "\n")
            fh.flush()
            logger.info(
                f"[infer] {spec.name}: {stop}/{n_rows} rows written -> {out_path.name}"
            )
    return out_path


def _with_instruction(msgs: List[dict], instruction: str) -> List[dict]:
    """Append an answer-format instruction to the last user turn."""
    if not msgs:
        return msgs
    out = [dict(m) for m in msgs]
    out[-1]["content"] = f"{out[-1]['content']}\n\n{instruction}"
    return out


def _reformat_last_user(msgs: List[dict], fn) -> List[dict]:
    """Rewrite the last user turn's content via ``fn`` (native prompt format)."""
    if not msgs:
        return msgs
    out = [dict(m) for m in msgs]
    out[-1]["content"] = fn(out[-1]["content"])
    return out


def _shard_path(output_dir: Path, name: str, config: HarnessConfig) -> Path:
    """Canonical inference path, or a per-shard variant when sharding is on."""
    if config.num_shards > 1:
        return (
            output_dir
            / f"inference_{name}.shard{config.shard_index}of{config.num_shards}.jsonl"
        )
    return output_dir / f"inference_{name}.jsonl"


def merge_shards(config: HarnessConfig) -> List[Path]:
    """Concatenate per-shard inference files into the canonical inference_<name>.jsonl.

    Rows are self-contained (each carries its own columns + inference), so a plain
    concatenation is correct regardless of shard order. Idempotent: re-merging just
    rewrites the canonical file from the shards currently present.
    """
    import re

    n = config.num_shards
    pat = re.compile(rf"^inference_(.+)\.shard\d+of{n}\.jsonl$")
    by_name: Dict[str, List[Path]] = {}
    for p in sorted(config.output_dir.glob(f"inference_*.shard*of{n}.jsonl")):
        m = pat.match(p.name)
        if m:
            by_name.setdefault(m.group(1), []).append(p)

    merged = []
    for name, parts in sorted(by_name.items()):
        canonical = config.output_dir / f"inference_{name}.jsonl"
        with canonical.open("w") as out:
            for part in sorted(parts):
                with part.open() as fh:
                    for line in fh:
                        if line.strip():
                            out.write(line if line.endswith("\n") else line + "\n")
        logger.info(f"[merge] {name}: {len(parts)} shards -> {canonical.name}")
        merged.append(canonical)
    return merged


def _completed_rows(path: Path) -> int:
    """Count fully-written jsonl rows, dropping any trailing partial line.

    A run killed mid-flush can leave a truncated last line; we rewrite the file
    with only complete lines so the resume append point is clean.
    """
    if not path.exists():
        return 0
    with path.open() as fh:
        lines = [ln for ln in fh if ln.endswith("\n") and ln.strip()]
    with path.open("w") as fh:
        fh.writelines(lines)
    return len(lines)


def _to_jsonable(obj):
    import numpy as np

    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def infer_all(config: HarnessConfig, only: Optional[List[str]] = None) -> List[Path]:
    """Run inference for every routable parquet in ``config.data_dir``."""
    from .config import PARQUET_BENCHMARKS, benchmark_matches
    from .data import discover_parquets

    task_of = {s.name: s.task_type for s in PARQUET_BENCHMARKS}
    parquets = discover_parquets(config.data_dir)
    if only:
        parquets = {
            k: v for k, v in parquets.items() if benchmark_matches(k, task_of[k], only)
        }
    if not parquets:
        logger.warning(f"No routable parquet benchmarks found in {config.data_dir}")
        return []

    llm = build_llm(config)
    outputs = []
    for name, path in parquets.items():
        outputs.append(infer_benchmark(llm, path, config))
    return outputs
