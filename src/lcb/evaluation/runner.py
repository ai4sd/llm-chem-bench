"""Evaluation orchestration.

Reads the inference jsonl files produced by :mod:`lcb.evaluation.inference`,
dispatches each to its evaluator, optionally runs the framework-driven text
benchmarks, and writes a consolidated ``results.json``.

Phase order mirrors the reference harness to avoid GPU contention: the forward
model and binding scorers run before any vLLM judge is loaded.
"""

from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from loguru import logger

from .config import HarnessConfig, TaskType
from .data import subsample
from .evaluators import (
    evaluate_molecular_design,
    evaluate_multiple_choice,
    evaluate_nmr,
    evaluate_reaction_forward,
    evaluate_reaction_retro,
)


def _load_inference(path: Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True)


def _inference_path(config: HarnessConfig, name: str) -> Path:
    return config.output_dir / f"inference_{name}.jsonl"


def _eval_path(config: HarnessConfig, name: str) -> Path:
    return config.output_dir / f"eval_{name}.jsonl"


def _retro_eval_path(config: HarnessConfig, name: str, fm_type: str) -> Path:
    """Retro eval file tagged by forward model, so several models coexist for
    later consensus (e.g. T5 on the cluster, OpenNMT run locally)."""
    return config.output_dir / f"eval_{name}__{fm_type}.jsonl"


def _retro_forward_specs(config: HarnessConfig) -> List[tuple]:
    """``(type, path)`` forward models to run for retro.

    Both ``t5_model_path`` and ``mt_model_path`` set -> run both (consensus);
    either alone -> just that one. Falls back to the single-model
    ``forward_model_type``/``forward_model_path`` override when neither is set.
    """
    specs = []
    if config.t5_model_path:
        specs.append(("t5", config.t5_model_path))
    if config.mt_model_path:
        specs.append(("molecular_transformer", config.mt_model_path))
    if not specs and config.forward_model_path:
        specs.append((config.forward_model_type, config.forward_model_path))
    return specs


def evaluate_parquet_benchmarks(
    config: HarnessConfig, results: Dict, only: Optional[List[str]] = None
) -> None:
    """Evaluate every parquet-backed benchmark whose inference jsonl exists.

    ``only`` restricts to matching benchmarks (see ``config.benchmark_matches``);
    None runs all. Anything not selected is skipped as if its file were absent.
    """
    from .config import PARQUET_BENCHMARKS, benchmark_matches

    PARQUET_BENCHMARKS = [
        s for s in PARQUET_BENCHMARKS if benchmark_matches(s.name, s.task_type, only)
    ]

    # ---- retro first (needs the forward model(s), no vLLM loaded) ----
    retro_specs = [
        s for s in PARQUET_BENCHMARKS if s.task_type is TaskType.REACTION_RETRO
    ]
    retro_present = [s for s in retro_specs if _inference_path(config, s.name).exists()]
    if retro_present:
        fwd_specs = _retro_forward_specs(config)
        if not fwd_specs:
            logger.warning(
                "Retro inference present but no forward model path set "
                "(--t5-model-path / --mt-model-path) - skipping retro."
            )
        for fm_type, fm_path in fwd_specs:
            # Resume: skip specs already scored by this model (tagged file exists),
            # and don't load the model at all if none are pending.
            pending = [
                s
                for s in retro_present
                if not _retro_eval_path(config, s.name, fm_type).exists()
            ]
            if not pending:
                logger.info(
                    f"[rxn_retro] {fm_type}: all evals present, skipping (resume)."
                )
                continue
            from .forward_model import build_forward_model

            forward_model = build_forward_model(config, fm_type, fm_path)
            for spec in pending:
                df = subsample(
                    _load_inference(_inference_path(config, spec.name)),
                    config.max_samples,
                    seed=config.subsample_seed,
                )
                # Written immediately (tagged by model), so a crash before the next
                # model still leaves this one's result on disk to resume from.
                evaluate_reaction_retro(
                    df,
                    forward_model,
                    _retro_eval_path(config, spec.name, fm_type),
                    pass_at_ks=config.sampling.pass_at_ks,
                )
            if hasattr(forward_model, "unload"):
                forward_model.unload()

        # Combine every forward model's tagged eval into a consensus round-trip
        # (works with one model too: consensus == that model).
        from .evaluators.reaction import combine_retro_consensus

        for spec in retro_present:
            tagged = sorted(config.output_dir.glob(f"eval_{spec.name}__*.jsonl"))
            if tagged:
                eval_paths = {p.stem.split("__", 1)[1]: p for p in tagged}
                results[spec.name] = combine_retro_consensus(
                    eval_paths, pass_at_ks=config.sampling.pass_at_ks
                )

    # ---- simple SMILES exact-match (CPU) ----
    for spec in PARQUET_BENCHMARKS:
        if spec.task_type not in {TaskType.REACTION_FORWARD, TaskType.NMR}:
            continue
        path = _inference_path(config, spec.name)
        if not path.exists():
            continue
        df = subsample(
            _load_inference(path), config.max_samples, seed=config.subsample_seed
        )
        evaluator = (
            evaluate_nmr
            if spec.task_type is TaskType.NMR
            else evaluate_reaction_forward
        )
        results[spec.name] = evaluator(
            df, _eval_path(config, spec.name), pass_at_ks=config.sampling.pass_at_ks
        )

    # ---- multiple choice: A-J letter exact-match (CPU) ----
    for spec in PARQUET_BENCHMARKS:
        if spec.task_type is not TaskType.MULTIPLE_CHOICE:
            continue
        path = _inference_path(config, spec.name)
        if not path.exists():
            continue
        df = subsample(
            _load_inference(path), config.max_samples, seed=config.subsample_seed
        )
        results[spec.name] = evaluate_multiple_choice(df, _eval_path(config, spec.name))

    # ---- molecular design (binding scorers, no vLLM loaded) ----
    md_specs = [
        s for s in PARQUET_BENCHMARKS if s.task_type is TaskType.MOLECULAR_DESIGN
    ]
    md_present = [s for s in md_specs if _inference_path(config, s.name).exists()]
    if md_present:
        from .binding import build_scorers

        scorers = build_scorers(config)
        for spec in md_present:
            df = subsample(
                _load_inference(_inference_path(config, spec.name)),
                config.max_samples,
                seed=config.subsample_seed,
            )
            results[spec.name] = evaluate_molecular_design(
                df,
                scorers=scorers,
                save_path=_eval_path(config, spec.name),
                mw_tol_da=config.mw_tol_da,
                synth_threshold=config.synth_threshold,
            )
        if scorers is not None:
            scorers.unload()


def evaluate_text_benchmarks(
    config: HarnessConfig, results: Dict, only: Optional[List[str]] = None
) -> None:
    """Run the framework-driven text benchmarks (loaded automatically)."""
    from .config import TaskType, benchmark_matches
    from .evaluators import chembench

    runners = {
        "chembench": lambda: chembench.evaluate_chembench(config),
    }
    for name, run in runners.items():
        if not benchmark_matches(name, TaskType.CHEMBENCH, only):
            continue
        try:
            results[name] = run()
        except Exception as exc:  # keep going; text evals depend on external repos
            logger.opt(exception=True).warning(f"[{name}] failed: {exc}")
            results[name] = {"error": str(exc)}


def write_results(config: HarnessConfig, results: Dict) -> Path:
    """Attach run metadata and write ``results.json``; return its path."""
    import math

    scalars = [
        v
        for r in results.values()
        if isinstance(r, dict)
        for k, v in r.items()
        if isinstance(v, (int, float))
        and not isinstance(v, bool)
        # route_diversity is a route count (>=1), not a 0-1 rate; keep it out.
        # tanimoto* are similarity diagnostics (and would double-weight NMR).
        # copy_rate / no_answer_rate are lower-is-better diagnostics, not accuracies.
        and k
        not in {
            "n_samples",
            "n_tasks",
            "route_diversity",
            "tanimoto",
            "tanimoto_top1",
            "copy_rate",
            "no_answer_rate",
        }
        and not math.isnan(v)
    ]
    if scalars:
        results["_headline_average"] = sum(scalars) / len(scalars)

    try:
        commit = (
            subprocess
            .check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        commit = None

    results["_meta"] = {
        "model": config.vllm.model,
        "forward_model_type": config.forward_model_type,
        "forward_model_path": config.forward_model_path,
        "max_samples": config.max_samples,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
    }

    config.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = config.output_dir / "results.json"
    with out_path.open("w") as fh:
        # allow_nan=False + sanitized values => strictly valid JSON (NaN -> null).
        json.dump(_sanitize(results), fh, indent=2, allow_nan=False)
    logger.info(f"Results written to {out_path}")
    return out_path


def _sanitize(obj):
    """Recursively coerce numpy scalars/arrays to native types and NaN/inf to None."""
    import math

    import numpy as np

    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return None if not math.isfinite(value) else value
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (str, int)) or obj is None:
        return obj
    return str(obj)


def combine_retro_consensus_run(config: HarnessConfig, name: str = "rxn_retro") -> Path:
    """Combine every ``eval_{name}__<tag>.jsonl`` in ``output_dir`` into a
    consensus round-trip and merge it into ``results.json``.

    Run after evaluating retro with each forward model separately (possibly on
    different machines): the tagged files are gathered by their glob and scored
    together. Needs >=1 tagged file; consensus is only informative with >=2.
    """
    from .evaluators.reaction import combine_retro_consensus

    paths = sorted(config.output_dir.glob(f"eval_{name}__*.jsonl"))
    if not paths:
        raise FileNotFoundError(
            f"No eval_{name}__<tag>.jsonl files in {config.output_dir}. "
            "Run `evaluate --only retro --forward-model-type ...` first."
        )
    eval_paths = {p.stem.split("__", 1)[1]: p for p in paths}
    logger.info(f"[rxn_retro:consensus] combining {list(eval_paths)}")

    results: Dict = {}
    existing = config.output_dir / "results.json"
    if existing.exists():
        results = {
            k: v
            for k, v in json.loads(existing.read_text()).items()
            if not k.startswith("_")
        }
    results[name] = combine_retro_consensus(
        eval_paths, pass_at_ks=config.sampling.pass_at_ks
    )
    return write_results(config, results)


def evaluate_all(
    config: HarnessConfig, include_text: bool = True, only: Optional[List[str]] = None
) -> Path:
    """Run every evaluation whose inputs are available and write results.json.

    A filtered run (``only`` set) merges into the existing results.json rather
    than replacing it, so you can evaluate the full suite once (e.g. on the
    cluster) and later add or refresh a single benchmark (e.g. the OpenNMT retro
    baseline run locally) without dropping the others.
    """
    results: Dict = {}
    if only:
        existing = config.output_dir / "results.json"
        if existing.exists():
            results = {
                k: v
                for k, v in json.loads(existing.read_text()).items()
                if not k.startswith("_")
            }
    evaluate_parquet_benchmarks(config, results, only=only)
    if include_text:
        evaluate_text_benchmarks(config, results, only=only)
    return write_results(config, results)
