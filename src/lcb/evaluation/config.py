"""Benchmark registry and configuration dataclasses."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional

# Absolute molecular-weight tolerance, in daltons, for the molecular-design
# constraint. Single source of truth: the evaluator gates on it
# (lcb.evaluation.properties.mw_matches) and the training reward uses it as the
# width of its Gaussian (lcb.modelling.reward_utils.calculate_mw_reward), so the
# two must not drift apart.
MW_TOL_DA = 30.0


class TaskType(str, Enum):
    """How a benchmark is scored."""

    NMR = "nmr"  # SMILES exact-match vs target
    REACTION_FORWARD = "rxn_fwd"  # SMILES exact-match vs target
    REACTION_RETRO = "rxn_retro"  # forward-model round-trip
    MOLECULAR_DESIGN = "mol_design"  # affinity / mw / fg / fragment / synth
    MULTIPLE_CHOICE = "mcq"  # A-J letter exact-match (mmlu, mmlu_pro)
    # Text benchmarks are driven by external frameworks, not the parquet loader.
    MMLU = "mmlu"  # legacy (lm_eval); mmlu now routes as MULTIPLE_CHOICE
    MMLU_PRO = "mmlu_pro"  # legacy (lm_eval)
    CHEMBENCH = "chembench"


@dataclass(frozen=True)
class BenchmarkSpec:
    """A single benchmark: how to find its data and how to score it."""

    name: str
    task_type: TaskType
    # Regex matched (case-insensitive) against a parquet file stem for routing.
    filename_pattern: Optional[str] = None
    # For text benchmarks: the concrete task ids handed to the framework.
    framework_tasks: List[str] = field(default_factory=list)

    def matches_stem(self, stem: str) -> bool:
        """True if a parquet file stem belongs to this benchmark."""
        return bool(self.filename_pattern) and bool(
            re.search(self.filename_pattern, stem, flags=re.IGNORECASE)
        )


# ---------------------------------------------------------------------------
# Parquet-backed benchmarks (loaded by lcb.evaluation.data).
# Order matters: the first matching pattern wins during auto-detection.
# ---------------------------------------------------------------------------
PARQUET_BENCHMARKS: List[BenchmarkSpec] = [
    # Specific retro sets must precede the generic `retro` pattern (first match wins).
    BenchmarkSpec("uspto50k_retro", TaskType.REACTION_RETRO, r"uspto.*retro"),
    BenchmarkSpec("orderly_retro", TaskType.REACTION_RETRO, r"orderly.*retro"),
    BenchmarkSpec("rxn_retro", TaskType.REACTION_RETRO, r"rxn.*retro|retro"),
    BenchmarkSpec("rxn_fwd", TaskType.REACTION_FORWARD, r"rxn.*fwd|rxn.*forward"),
    BenchmarkSpec(
        "nmr_gym_1H_13C_de_novo", TaskType.NMR, r"1h.*13c.*nmr.*gym.*de.?novo"
    ),
    BenchmarkSpec("nmr_gym_13C_de_novo", TaskType.NMR, r"13c.*nmr.*gym.*de.?novo"),
    BenchmarkSpec(
        "molecular_design", TaskType.MOLECULAR_DESIGN, r"mol.*design|mol.*gen|binding"
    ),
    BenchmarkSpec("mmlu_pro_chem", TaskType.MULTIPLE_CHOICE, r"mmlu.*pro"),
    BenchmarkSpec("mmlu_chem", TaskType.MULTIPLE_CHOICE, r"mmlu"),
    BenchmarkSpec(
        "nmr_alberts_1H_13C_de_novo", TaskType.NMR, r"1h.*13c.*alberts.*de.?novo"
    ),
    BenchmarkSpec("nmr_alberts_13C_de_novo", TaskType.NMR, r"13c.*alberts.*de.?novo"),
    BenchmarkSpec(
        "nmr_astra_1H_13C_de_novo", TaskType.NMR, r"1h.*13c.*astra.*de.?novo"
    ),
    BenchmarkSpec("nmr_astra_13C_de_novo", TaskType.NMR, r"13c.*astra.*de.?novo"),
]

# ---------------------------------------------------------------------------
# Text benchmarks (driven by external frameworks).
# ---------------------------------------------------------------------------
# mmlu / mmlu_pro moved to PARQUET_BENCHMARKS (local parquet, no lm_eval).
TEXT_BENCHMARKS: List[BenchmarkSpec] = [
    BenchmarkSpec("chembench", TaskType.CHEMBENCH),
]

# Columns that unambiguously identify a molecular-design parquet.
MOLECULAR_DESIGN_COLUMNS = {"desired_properties", "protein"}


def benchmark_matches(
    name: str, task_type: "TaskType", only: Optional[List[str]]
) -> bool:
    """Whether a benchmark is selected by the ``--only`` tokens.

    ``only`` is None/empty -> everything runs. Otherwise a benchmark matches if
    any token is a substring of its name or equals its task-type value (both
    case-insensitive). So ``nmr`` selects every ``nmr_*`` benchmark, ``retro``
    selects ``rxn_retro``, and an exact name like ``mmlu_pro_chem`` still works.
    """
    if not only:
        return True
    name_l, tt_l = name.lower(), task_type.value.lower()
    return any(t.lower() in name_l or t.lower() == tt_l for t in only)


def detect_parquet_benchmark(
    stem: str, columns: Optional[List[str]] = None
) -> Optional[BenchmarkSpec]:
    """Route a parquet file to a benchmark spec via columns, then filename."""
    if columns is not None and MOLECULAR_DESIGN_COLUMNS.issubset(set(columns)):
        return next(
            b for b in PARQUET_BENCHMARKS if b.task_type is TaskType.MOLECULAR_DESIGN
        )
    for spec in PARQUET_BENCHMARKS:
        if spec.matches_stem(stem):
            return spec
    return None


# ---------------------------------------------------------------------------
# Runtime configuration.
# ---------------------------------------------------------------------------
@dataclass
class SamplingConfig:
    """Generation settings for the model under test."""

    max_tokens: int = 4096
    temperature: float = 1.0
    top_p: float = 1.0
    # pass@k: sample num_samples>=max(pass_at_ks) completions per prompt once,
    # then estimate each k. num_samples=1 keeps single-sample top-1 behavior.
    num_samples: int = 10
    pass_at_ks: tuple = (1, 2, 5, 10)
    # Reasoning models: strip these via chat template + clean_trace downstream.
    enable_thinking: bool = True
    add_generation_prompt: bool = True
    seed: Optional[int] = 42
    # End-of-thinking delimiter. Required by lm_eval when enable_thinking=True
    # (everything up to and including its last occurrence is discarded before
    # scoring). Match your model's template (e.g. "</think>" or "<|think_end|>").
    think_end_token: str = "</think>"


@dataclass
class VLLMConfig:
    """vLLM engine settings."""

    model: str = ""
    tensor_parallel_size: int = 1
    data_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    max_model_len: Optional[int] = None
    max_num_seqs: int = 256
    trust_remote_code: bool = True
    enforce_eager: bool = False
    openai_base_url: Optional[str] = None
    dtype: str = "auto"
    chat_template: Optional[str] = None
    rope_scaling: Optional[dict] = None


@dataclass
class HarnessConfig:
    """Everything the harness needs for a run."""

    # Data / IO.
    data_dir: Path = Path("data")
    output_dir: Path = Path("results")

    # Model under test.
    vllm: VLLMConfig = field(default_factory=VLLMConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    answer_instruction: Optional[str] = None

    # Retro forward model(s). Give both paths to run T5 and the Molecular
    # Transformer and combine them into a consensus round-trip; give one to run
    # just that model. forward_model_type/path stay as a single-model override.
    forward_model_type: str = "molecular_transformer"  # or "t5"
    forward_model_path: Optional[str] = None
    forward_beam_size: int = 5
    t5_model_path: Optional[str] = None
    mt_model_path: Optional[str] = None
    # The Molecular Transformer runs via upstream OpenNMT-py 2.3.0's onmt_translate,
    # which can't share this env (its own torch/torchtext); point mt_python at an
    # interpreter where `pip install opennmt-py==2.3.0` succeeded.
    mt_python: str = "python"
    # GPUs for the MT: None = auto (all visible CUDA devices), "cpu"/"" = CPU,
    # "0,2" = those device ids. One subprocess per device (pinned via
    # CUDA_VISIBLE_DEVICES), since the rxn wrapper only ever addresses device 0.
    mt_gpus: Optional[str] = None

    # Molecular-design scorers (lcb).
    bimca_model_path: Optional[str] = None
    dfr_model_path: Optional[str] = None
    mw_tol_da: float = MW_TOL_DA
    synth_threshold: float = 3.0

    # Debugging: cap every benchmark to this many rows (None = full run).
    max_samples: Optional[int] = None
    # Seed for max_samples subsampling. Fixed so runs are reproducible.
    subsample_seed: int = 42
    # Resumability: flush inference to disk every this many rows so a killed run
    # can resume from the partial jsonl (see lcb.evaluation.inference).
    checkpoint_every: int = 10000

    # Data-parallel sharding for inference: process rows[shard_index::num_shards].
    # Each shard writes its own inference_<name>.shard<i>of<N>.jsonl (merged before
    # scoring). num_shards=1 => no sharding (single canonical file). Lets one pod
    # run N single-GPU inference processes in parallel instead of vLLM offline DP.
    shard_index: int = 0
    num_shards: int = 1


# Tokens reserved for the prompt when clamping generation length to the context.
# max_model_len bounds prompt + output; asking for max_tokens == max_model_len
# leaves no room for the prompt and vLLM rejects the request. Reserve this much
# for the prompt on context-limited models (e.g. aya-8b / ChemDFM at 8192).
PROMPT_RESERVE_TOKENS = 2048


def effective_max_tokens(config: "HarnessConfig") -> int:
    """`max_tokens` clamped to fit within max_model_len alongside the prompt.

    No-op when max_model_len is unset or already leaves room; otherwise caps
    output to max_model_len - PROMPT_RESERVE_TOKENS (never below 256). Large-context
    models keep the full max_tokens; only context-limited ones get reduced.
    """
    mt = config.sampling.max_tokens
    ctx = config.vllm.max_model_len
    if ctx is not None and ctx - PROMPT_RESERVE_TOKENS < mt:
        return max(256, ctx - PROMPT_RESERVE_TOKENS)
    return mt
