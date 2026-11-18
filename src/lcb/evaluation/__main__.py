"""Command-line interface for the chemistry eval harness.

Examples
--------
List routable benchmarks in a data folder::

    python -m lcb.evaluation list-benchmarks --data-dir data/

Run inference over the parquet benchmarks::

    python -m lcb.evaluation infer --model /path/to/model --data-dir data/ \
        --output-dir results/ --tensor-parallel-size 4

Evaluate the produced inference files (parquet tasks + text benchmarks)::

    python -m lcb.evaluation evaluate --model /path/to/model --output-dir results/ \
        --forward-model-path /path/to/molecular_transformer.pt \
        --bimca-model-path ... --dfr-model-path ...

Do both in one go::

    python -m lcb.evaluation run --model /path/to/model --data-dir data/ ...
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import click

from .config import HarnessConfig, SamplingConfig, VLLMConfig


def _build_config(
    model: str,
    data_dir: Path,
    output_dir: Path,
    tensor_parallel_size: int,
    data_parallel_size: int,
    max_num_seqs: int,
    gpu_memory_utilization: float,
    max_model_len: Optional[int],
    max_tokens: int,
    temperature: float,
    num_samples: int,
    pass_at_ks: str,
    enable_thinking: bool,
    think_end_token: str,
    chat_template: Optional[str],
    rope_scaling: Optional[str],
    answer_instruction: Optional[str],
    forward_model_type: str,
    forward_model_path: Optional[str],
    forward_beam_size: int,
    t5_model_path: Optional[str],
    mt_model_path: Optional[str],
    mt_python: str,
    mt_gpus: Optional[str],
    bimca_model_path: Optional[str],
    dfr_model_path: Optional[str],
    mw_tol_da: float,
    synth_threshold: float,
    max_samples: Optional[int],
    subsample_seed: int,
    checkpoint_every: int,
    shard: int,
    num_shards: int,
) -> HarnessConfig:
    ks = tuple(int(x) for x in pass_at_ks.split(",") if x.strip())
    if max(ks) > num_samples:
        raise click.BadParameter(
            f"--pass-at-ks max ({max(ks)}) exceeds --num-samples ({num_samples})"
        )
    return HarnessConfig(
        data_dir=Path(data_dir),
        output_dir=Path(output_dir),
        vllm=VLLMConfig(
            model=model,
            tensor_parallel_size=tensor_parallel_size,
            data_parallel_size=data_parallel_size,
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            chat_template=chat_template,
            rope_scaling=json.loads(rope_scaling) if rope_scaling else None,
        ),
        sampling=SamplingConfig(
            max_tokens=max_tokens,
            temperature=temperature,
            num_samples=num_samples,
            pass_at_ks=ks,
            enable_thinking=enable_thinking,
            think_end_token=think_end_token,
        ),
        answer_instruction=answer_instruction,
        forward_model_type=forward_model_type,
        forward_model_path=forward_model_path,
        forward_beam_size=forward_beam_size,
        t5_model_path=t5_model_path,
        mt_model_path=mt_model_path,
        mt_python=mt_python,
        mt_gpus=mt_gpus,
        bimca_model_path=bimca_model_path,
        dfr_model_path=dfr_model_path,
        mw_tol_da=mw_tol_da,
        synth_threshold=synth_threshold,
        max_samples=max_samples,
        subsample_seed=subsample_seed,
        checkpoint_every=checkpoint_every,
        shard_index=shard,
        num_shards=num_shards,
    )


# Shared options so the three subcommands accept the same flags.
def _common_options(func):
    options = [
        click.option(
            "--model", required=True, help="Path/name of the model under test."
        ),
        click.option(
            "--data-dir", type=click.Path(path_type=Path), default=Path("data")
        ),
        click.option(
            "--output-dir", type=click.Path(path_type=Path), default=Path("results")
        ),
        click.option("--tensor-parallel-size", type=int, default=1),
        click.option(
            "--data-parallel-size",
            type=int,
            default=1,
            help="vLLM data-parallel replicas (each single-GPU). Use with "
            "--tensor-parallel-size 1 for throughput on models that fit on one GPU.",
        ),
        click.option(
            "--max-num-seqs",
            type=int,
            default=256,
            help="Max concurrent sequences vLLM schedules. KV cache is the real "
            "limiter; setting this large just wastes activation memory.",
        ),
        click.option("--gpu-memory-utilization", type=float, default=0.9),
        click.option("--max-model-len", type=int, default=None),
        click.option("--max-tokens", type=int, default=4096),
        click.option("--temperature", type=float, default=1.0),
        click.option(
            "--num-samples",
            type=int,
            default=10,
            help="Completions sampled per prompt for pass@k (>=max --pass-at-ks).",
        ),
        click.option(
            "--pass-at-ks",
            default="1,2,5,10",
            help="Comma-separated k values for pass@k (SMILES tasks only).",
        ),
        click.option("--enable-thinking/--no-thinking", default=True),
        click.option(
            "--think-end-token",
            default="</think>",
            help="End-of-thinking delimiter for lm_eval (e.g. </think> or <|think_end|>).",
        ),
        click.option(
            "--chat-template",
            default=None,
            help="Jinja chat template (path or inline) for models whose "
            "tokenizer ships none, e.g. AI4Chem/ChemLLM-7B-Chat.",
        ),
        click.option(
            "--rope-scaling",
            default=None,
            help="JSON RoPE-scaling dict to extend a model past its trained "
            'context, e.g. \'{"rope_type":"linear","factor":4.0}\' to take '
            "ChemDFM's 2048 to 8192 (set --max-model-len 8192 too).",
        ),
        click.option(
            "--answer-instruction",
            default=None,
            help="Appended to structure-task prompts so baselines emit a "
            "parseable <smiles> answer. Omit for models SFT'd to our format.",
        ),
        click.option(
            "--forward-model-type",
            default="t5",
            type=click.Choice(["molecular_transformer", "t5"]),
            help="Single-model override; ignored when --t5-model-path/"
            "--mt-model-path are given.",
        ),
        click.option(
            "--forward-model-path",
            default=None,
            help="Single-model override (paired with --forward-model-type).",
        ),
        click.option("--forward-beam-size", type=int, default=5),
        click.option(
            "--t5-model-path",
            default=None,
            help="T5 forward-model checkpoint dir. Give this and/or "
            "--mt-model-path to run retro; both => T5 + MT consensus.",
        ),
        click.option(
            "--mt-model-path",
            default=None,
            help="Molecular Transformer checkpoint (.pt), run via rxn-onmt-utils.",
        ),
        click.option(
            "--mt-python",
            default="python",
            help="Interpreter of the env where rxn-onmt-utils is installed "
            "(rxn OpenNMT-py fork needs torch<1.6, so a separate env).",
        ),
        click.option(
            "--mt-gpus",
            default=None,
            help="GPUs for the Molecular Transformer: omit=auto (all visible), "
            "'cpu'=CPU, '0,2'=those ids. One subprocess per GPU.",
        ),
        click.option("--bimca-model-path", default=None),
        click.option("--dfr-model-path", default=None),
        click.option(
            "--mw-tol-da",
            type=float,
            default=30.0,
            help="Absolute MW tolerance in Da (matches training reward sigma).",
        ),
        click.option("--synth-threshold", type=float, default=3.0),
        click.option(
            "--max-samples",
            type=int,
            default=None,
            help="Cap rows per benchmark, incl. chembench (deterministic subset).",
        ),
        click.option(
            "--subsample-seed",
            type=int,
            default=42,
            help="Seed for --max-samples subsampling (fixed for reproducibility).",
        ),
        click.option(
            "--checkpoint-every",
            type=int,
            default=1000,
            help="Flush inference to disk every N rows so runs resume from partial output.",
        ),
        click.option(
            "--shard",
            type=int,
            default=0,
            help="This process's shard index [0, num-shards). Data-parallel inference: "
            "each shard does rows[shard::num-shards] into its own file.",
        ),
        click.option(
            "--num-shards",
            type=int,
            default=1,
            help="Total inference shards (e.g. one per GPU). Merge with `merge-shards` before `evaluate`.",
        ),
    ]
    for option in reversed(options):
        func = option(func)
    return func


def _init_mp():
    """vLLM needs the spawn start method on aarch64/GH200; harmless elsewhere."""
    import multiprocessing as mp

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass


@click.group()
def cli():
    """Chemistry LLM evaluation harness."""


@cli.command("list-benchmarks")
@click.option("--data-dir", type=click.Path(path_type=Path), default=Path("data"))
def list_benchmarks(data_dir: Path):
    """Show which parquet files route to which benchmark."""
    from .config import TEXT_BENCHMARKS
    from .data import discover_parquets

    click.echo("Parquet benchmarks:")
    found = discover_parquets(data_dir)
    if not found:
        click.echo(f"  (none found in {data_dir})")
    for name, path in found.items():
        click.echo(f"  {name:16s} <- {path.name}")
    click.echo("\nText benchmarks (framework-driven):")
    for spec in TEXT_BENCHMARKS:
        tasks = ", ".join(spec.framework_tasks) or "(repo default)"
        click.echo(f"  {spec.name:16s} [{spec.task_type.value}]  {tasks}")


_ONLY_HELP = (
    "Comma-separated benchmark filter; a token matches by substring of the "
    "benchmark name or its task type (e.g. 'nmr' runs all nmr_*, 'retro' runs "
    "rxn_retro). Omit to run everything."
)


def _parse_only(only: Optional[str]) -> Optional[list]:
    tokens = [t.strip() for t in only.split(",")] if only else []
    return [t for t in tokens if t] or None


@cli.command("infer")
@_common_options
@click.option("--only", default=None, help=_ONLY_HELP)
def infer_cmd(only: Optional[str], **kwargs):
    """Run vLLM inference over the parquet benchmarks."""
    _init_mp()
    from .inference import infer_all

    config = _build_config(**kwargs)
    paths = infer_all(config, only=_parse_only(only))
    click.echo(f"Wrote {len(paths)} inference file(s) to {config.output_dir}")


@cli.command("evaluate")
@_common_options
@click.option("--no-text", is_flag=True, help="Skip framework-driven text benchmarks.")
@click.option("--only", default=None, help=_ONLY_HELP)
def evaluate_cmd(no_text: bool, only: Optional[str], **kwargs):
    """Evaluate previously produced inference files."""
    _init_mp()
    from .runner import evaluate_all

    config = _build_config(**kwargs)
    out = evaluate_all(config, include_text=not no_text, only=_parse_only(only))
    click.echo(f"Results: {out}")


@cli.command("combine-retro")
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("results"))
@click.option("--pass-at-ks", default="1,2,5,10")
def combine_retro_cmd(output_dir: Path, pass_at_ks: str):
    """Merge per-forward-model retro evals into a consensus round-trip.

    Evaluate retro once per forward model (writes eval_rxn_retro__<tag>.jsonl),
    e.g. T5 on the cluster and OpenNMT locally, then run this to add
    consensus_strict/any metrics to results.json.
    """
    from .runner import combine_retro_consensus_run

    ks = tuple(int(x) for x in pass_at_ks.split(",") if x.strip())
    config = HarnessConfig(
        output_dir=Path(output_dir), sampling=SamplingConfig(pass_at_ks=ks)
    )
    out = combine_retro_consensus_run(config)
    click.echo(f"Results: {out}")


@cli.command("merge-shards")
@_common_options
@click.option("--only", default=None, help=_ONLY_HELP)
def merge_shards_cmd(only: Optional[str], **kwargs):
    """Concatenate per-shard inference files into canonical inference_<name>.jsonl.

    Run after the sharded `infer` processes finish and before `evaluate`. Uses only
    --output-dir and --num-shards; other flags are accepted (shared option set) and
    ignored, so the same arg string works for infer/merge-shards/evaluate.
    """
    _ = only  # accepted for arg-string parity with infer/evaluate; merge globs all
    from .inference import merge_shards

    config = _build_config(**kwargs)
    merged = merge_shards(config)
    click.echo(f"Merged {len(merged)} benchmark(s) from {config.num_shards} shards.")


@cli.command("run")
@_common_options
@click.option("--no-text", is_flag=True, help="Skip framework-driven text benchmarks.")
@click.option("--only", default=None, help=_ONLY_HELP)
def run_cmd(no_text: bool, only: Optional[str], **kwargs):
    """Run inference and evaluation end-to-end for the parquet benchmarks."""
    _init_mp()
    from .inference import infer_all
    from .runner import evaluate_all

    config = _build_config(**kwargs)
    only_list = _parse_only(only)
    infer_all(config, only=only_list)
    out = evaluate_all(config, include_text=not no_text, only=only_list)
    click.echo(f"Results: {out}")


if __name__ == "__main__":
    cli()
