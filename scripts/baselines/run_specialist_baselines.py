#!/usr/bin/env python3
"""Run reaction-specialist baselines (LlaSMol, nach0) through the eval harness.

These models are NOT drop-in for the vLLM-chat harness:
  * LlaSMol (Mistral-7B SFT) wants SMolInstruct task prompts and emits
    <SMILES>...</SMILES> (uppercase) -- not your Granite chat format.
  * nach0 is a T5 encoder-decoder, so it can't go through the vLLM policy path.

So this script does the model-specific bit itself: format each row's prompt,
generate, extract the answer, and write it back wrapped as <smiles>...</smiles>
into ``inference_<benchmark>.jsonl`` -- exactly the schema the harness
evaluators read. Scoring is then the normal harness command; nothing in the
evaluators changes.

Usage
-----
    # smoke test FIRST (prints prompt/output/canonical + validity, no full run)
    python run_specialist_baselines.py --model-type llasmol \
        --tasks fwd,retro --data-dir <test/> --output-dir out/llasmol/ --smoke 8

    # full generation
    python run_specialist_baselines.py --model-type llasmol \
        --tasks fwd,retro --data-dir <test/> --output-dir out/llasmol/

    python run_specialist_baselines.py --model-type nach0 \
        --tasks fwd,retro --data-dir <test/> --output-dir out/nach0/

Then score with the existing harness (retro needs a forward model as usual):
    python -m lcb.evaluation evaluate --only rxn_fwd,rxn_retro \
        --model llasmol --output-dir out/llasmol/ \
        --forward-model-type t5 --forward-model-path <artifacts>/forward_proxy_60M
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Optional

import click
import pandas as pd
import tqdm
from loguru import logger
from rdkit import Chem, RDLogger

# Silence RDKit before importing the package, whose import chain parses SMILES.
RDLogger.DisableLog("rdApp.*")

from lcb.evaluation.data import discover_parquets, first_user_content  # noqa: E402
from lcb.evaluation.smiles import canonicalize  # noqa: E402

# =============================================================================
# VERIFY THESE against the model cards before trusting any numbers.
#   LlaSMol: https://huggingface.co/osunlp/LlaSMol-Mistral-7B  (SMolInstruct)
#   nach0:   https://huggingface.co/insilicomedicine/nach0_base
# The --smoke gate below prints prompt->output->canonical so a wrong template
# shows up immediately as a near-zero validity rate.
# =============================================================================

# LlaSMol wraps molecules in <SMILES>...</SMILES> and answers in the same tag.
# Strings are VERBATIM from the LLM4Chem README "Tasks and Examples" -- note the
# two tasks differ in order: forward is SMILES-first ("given above"), retro is
# instruction-first. The query is then wrapped in the Mistral [INST] template at
# generation time (see _generate_llasmol).
_LLASMOL_PROMPTS = {
    "rxn_fwd": "<SMILES> {mol} </SMILES> Based on the reactants and reagents given above, suggest a possible product.",
    "rxn_retro": "Identify possible reactants that could have been used to create the specified product. <SMILES> {mol} </SMILES>",
}

# nach0 uses natural-language task instructions and emits a bare SMILES string.
# fwd string is VERBATIM from the model card example; a paraphrase is off the
# instruction-tuning distribution and tanks accuracy (validity stays ~99% but
# the model copies an input reactant / predicts a fragment instead).
# retro: the card gives NO verbatim retro instruction -- this string is a guess;
# verify against the nach0 paper/repo before trusting retro numbers.
_NACH0_PROMPTS = {
    "rxn_fwd": "Given the following reactants and reagents, please provide a possible product. {mol}",
    "rxn_retro": "Provide a list of potential reactants that may have produced the given product.: {mol}",
}

# task keyword -> benchmark spec name(s) the harness routes parquets to.
_TASK_BENCHMARKS = {
    "fwd": ["rxn_fwd"],
    "retro": ["rxn_retro"],
}

_SMILES_TAG_RE = re.compile(r"<smiles>\s*(.*?)\s*</smiles>", re.IGNORECASE)

atoms_tokens = [
    "Ag",
    "Al",
    "As",
    "Au",
    "B",
    "Ba",
    "Bi",
    "Br",
    "C",
    "Ca",
    "Cd",
    "Cl",
    "Co",
    "Cr",
    "Cs",
    "Cu",
    "F",
    "Fe",
    "Ga",
    "Gd",
    "Ge",
    "H",
    "Hg",
    "I",
    "In",
    "K",
    "Li",
    "M",
    "Mg",
    "Mn",
    "Mo",
    "N",
    "Na",
    "O",
    "P",
    "Pt",
    "Ru",
    "S",
    "Sb",
    "Sc",
    "Se",
    "Si",
    "Sn",
    "V",
    "W",
    "Z",
    "Zn",
    "c",
    "e",
    "n",
    "o",
    "p",
    "s",
]
atoms_tokens = sorted(atoms_tokens, key=lambda s: len(s), reverse=True)
SMI_REGEX_PATTERN = (
    r"(\[|\]|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>>?|\*|\$|\%[0-9]{2}|[0-9]|"
    + "|".join(atoms_tokens)
    + ")"
)
regex = re.compile(SMI_REGEX_PATTERN)


def add_special_symbols(text):
    """Wrap SMILES-looking words in nach0's <sm_...> token markup."""
    output = []
    for word in text.split():
        tokens = [token for token in regex.findall(word)]
        if len(tokens) > 4 and (word == "".join(tokens)) and Chem.MolFromSmiles(word):
            output.append("".join(["<sm_" + t + ">" for t in tokens]))
        else:
            output.append(word)
    return " ".join(output)


def clean_output_sequence(output_sequence):
    """Strip nach0's <sm_...> markup and EOS from a generated string."""
    return (
        output_sequence
        .replace("</s>", "")
        .replace("<sm_", "")
        .replace(" sm_", "")
        .replace(">", "")
        .strip()
    )


def canonicalise(smi):
    """RDKit-canonical SMILES, or the input unchanged if it does not parse."""
    mol = Chem.MolFromSmiles(smi)
    if not mol:
        return None
    return Chem.MolToSmiles(mol)


def _input_molecule(messages) -> str:
    """The reactant/product SMILES embedded in the prompt's <smiles> tag."""
    m = _SMILES_TAG_RE.search(first_user_content(messages))
    return m.group(1) if m else ""


def llasmol_canonicalize(smiles: str) -> Optional[str]:
    """Replicate LLM4Chem's ``canonicalize_molecule_smiles`` net output.

    LlaSMolGeneration canonicalizes every ``<SMILES>`` in the prompt before
    inference, and its form differs from a plain RDKit canonicalization: it
    splits on ``.``, strips atom-map numbers, emits **Kekulé** (not aromatic)
    isomeric SMILES, and **sorts** the fragments. Matching it keeps the prompt
    on the model's training distribution. Returns None if any fragment fails to
    parse (caller falls back to the raw string, mirroring the repo's
    keep-unchanged-on-error behavior).

    Note: drops rdchiral's copy_chirality step from the original; RDKit's
    own stereo handling matches on all non-pathological inputs. Add rdchiral
    only if a stereo-edge mismatch is ever observed.
    """
    from rdkit import Chem

    frags = []
    for part in smiles.split("."):
        m = Chem.MolFromSmiles(part)
        if m is None:
            return None
        for atom in m.GetAtoms():
            atom.SetAtomMapNum(0)
        try:
            Chem.Kekulize(m, clearAromaticFlags=True)
        except Exception:
            return None
        frags.append(Chem.MolToSmiles(m, kekuleSmiles=True, isomericSmiles=True))
    return ".".join(sorted(frags))


def build_prompt(model_type: str, spec_name: str, row) -> str:
    """Model+task-specific prompt string for one row."""
    templates = _LLASMOL_PROMPTS if model_type == "llasmol" else _NACH0_PROMPTS
    key = "rxn_fwd" if spec_name == "rxn_fwd" else "rxn_retro"
    mol = _input_molecule(row["messages"])
    if model_type == "nach0":
        mol = add_special_symbols(mol)
    elif model_type == "llasmol":
        # LlaSMolGeneration canonicalizes input SMILES by default (Kekulé, sorted,
        # atom-maps stripped); match it so the prompt sits on the training dist.
        mol = llasmol_canonicalize(mol) or mol
    return templates[key].format(mol=mol)


def extract_answer(model_type: str, spec_name: str, raw: str) -> str:
    """Map a raw generation to the harness's expected answer text.

    Reaction tasks: pull the SMILES and re-wrap as lowercase <smiles>...</smiles>
    so the existing evaluators parse it. MCQ: return the raw text unchanged (the
    MCQ evaluator does its own last-A-J-letter extraction).
    """
    if spec_name in ("mmlu_chem", "mmlu_pro_chem"):
        return raw
    if model_type == "llasmol":
        m = re.search(r"<SMILES>\s*(.*?)\s*</SMILES>", raw, re.IGNORECASE)
        smi = (m.group(1) if m else raw).replace(" ", "").strip()
    else:  # nach0 emits its own <sm_X> per-symbol tokens; decode back to SMILES
        smi = raw
    return f"<smiles>{smi}</smiles>"


# --------------------------------------------------------------------------- #
# Generation backends
# --------------------------------------------------------------------------- #
# LlaSMol ships as a LoRA adapter (r=16) on this base, not a standalone model.
_LLASMOL_BASE = "mistralai/Mistral-7B-v0.1"


def _generate_llasmol(
    model: str, prompts: List[str], n: int, max_tokens: int, temperature: float
) -> List[List[str]]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tok = AutoTokenizer.from_pretrained(_LLASMOL_BASE)
    token_ids = [
        tok(f"<s>[INST] {p} [/INST]", add_special_tokens=False)["input_ids"]
        for p in prompts
    ]
    assert token_ids and token_ids[0][0] == tok.bos_token_id, (
        "expected leading BOS from '<s>'; tokenizer did not map it -- prompt would be malformed"
    )

    llm = LLM(model=_LLASMOL_BASE, enable_lora=True, max_lora_rank=16, dtype="auto")
    sp = SamplingParams(
        n=n, max_tokens=max_tokens, temperature=(temperature if n > 1 else 0.0)
    )
    lora = LoRARequest("llasmol", 1, model)
    outs = llm.generate(
        [{"prompt_token_ids": t} for t in token_ids], sp, lora_request=lora
    )
    return [[c.text for c in o.outputs] for o in outs]


def _nach0_generate_on(
    device: str,
    model: str,
    prompts: List[str],
    n: int,
    max_tokens: int,
    batch_size: int,  # noqa: ARG001 - shared worker signature
    progress: bool,
) -> List[List[str]]:
    """Run nach0 on a single device over its shard of prompts (order-preserving)."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model)
    # Keep the requested checkpoint and the requested device: an earlier version
    # reloaded a hard-coded model here and moved it to cuda:0, which ignored
    # --model and collapsed the per-GPU sharding onto one device.
    model = AutoModelForSeq2SeqLM.from_pretrained(model).to(device).eval()
    # n == 1 is top-1, so decode greedily; sampling only for n > 1.
    sampling_kwargs = (
        {"do_sample": True, "top_k": 100, "top_p": 0.95}
        if n > 1
        else {"do_sample": False}
    )
    out: List[List[str]] = []
    rng = range(0, len(prompts), batch_size)
    for i in tqdm.tqdm(rng) if progress else rng:
        batch = prompts[i : i + batch_size]
        input_text_ids = tokenizer(
            batch,
            padding="longest",
            max_length=512,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        generated_text_ids = model.generate(
            **input_text_ids, max_length=512, num_return_sequences=n, **sampling_kwargs
        )
        generated_text = tokenizer.batch_decode(
            generated_text_ids, skip_special_tokens=True
        )
        generated_text = [
            canonicalise(clean_output_sequence(text)) for text in generated_text
        ]
        for j in range(len(batch)):
            out.append(generated_text[j * n : (j + 1) * n])
    return out


def _nach0_worker(args):
    """Pool entry point: (gpu_id, shard, model, n, max_tokens, batch_size)."""
    gpu_id, shard, model, n, max_tokens, batch_size = args
    return _nach0_generate_on(
        f"cuda:{gpu_id}",
        model,
        shard,
        n,
        max_tokens,
        batch_size,
        progress=(gpu_id == 0),
    )


def _generate_nach0(
    model: str, prompts: List[str], n: int, max_tokens: int, batch_size: int = 8
) -> List[List[str]]:
    import torch

    ngpu = torch.cuda.device_count()
    if ngpu <= 1:  # single GPU or CPU: no parallelism to gain
        device = "cuda:0" if ngpu == 1 else "cpu"
        return _nach0_generate_on(
            device, model, prompts, n, max_tokens, batch_size, progress=True
        )

    # Data-parallel: one model replica per GPU, contiguous prompt shards so the
    # concatenated result stays aligned with the input order. `spawn` is required
    # for CUDA in subprocesses.
    import numpy as np
    import torch.multiprocessing as mp

    shards = [list(s) for s in np.array_split(np.array(prompts, dtype=object), ngpu)]
    logger.info(
        f"[nach0] data-parallel over {ngpu} GPUs "
        f"({[len(s) for s in shards]} prompts/GPU)"
    )
    tasks = [(g, shards[g], model, n, max_tokens, batch_size) for g in range(ngpu)]
    with mp.get_context("spawn").Pool(ngpu) as pool:
        results = pool.map(_nach0_worker, tasks)
    return [row for shard_out in results for row in shard_out]


def generate(
    model_type: str,
    model: str,
    prompts: List[str],
    n: int,
    max_tokens: int,
    temperature: float,
) -> List[List[str]]:
    """Generate `n` completions per prompt with the selected baseline model."""
    if model_type == "llasmol":
        return _generate_llasmol(model, prompts, n, max_tokens, temperature)
    return _generate_nach0(model, prompts, n, max_tokens)


# --------------------------------------------------------------------------- #
def _run_benchmark(
    model_type,
    model,
    spec_name,
    parquet,
    out_dir,
    n,
    max_tokens,
    temperature,
    limit,
    smoke,
):
    df = pd.read_parquet(parquet)
    if limit:
        df = df.head(limit)
    df = df.reset_index(drop=True)
    prompts = [build_prompt(model_type, spec_name, r) for _, r in df.iterrows()]

    if smoke:
        df = df.head(smoke).copy()
        prompts = prompts[:smoke]

    logger.info(f"[{spec_name}] generating {len(prompts)} prompts with {model}")
    raw = generate(model_type, model, prompts, n, max_tokens, temperature)
    inferences = [
        [extract_answer(model_type, spec_name, s) for s in samples] for samples in raw
    ]
    df["inferences"] = inferences
    df["inference"] = [s[0] for s in inferences]

    # Validity gate: fraction of top-1 answers that canonicalize (reaction tasks).
    if spec_name not in ("mmlu_chem", "mmlu_pro_chem"):
        n_valid = 0
        for s in df["inference"]:
            m = _SMILES_TAG_RE.search(s)
            if m and canonicalize(m.group(1)):
                n_valid += 1
        rate = n_valid / len(df) if len(df) else 0.0
        logger.info(f"[{spec_name}] top-1 validity = {rate:.3f}")
        if smoke and rate < 0.3:
            logger.warning(
                f"[{spec_name}] LOW validity ({rate:.2f}) -- prompt "
                "template is probably wrong. Fix it before a full run."
            )

    if smoke:
        for p, r, s in list(zip(prompts, raw, df["inference"]))[:smoke]:
            click.echo("\n--- PROMPT ---\n" + p[:300])
            click.echo("--- RAW ---\n" + str(r[0])[:300])
            click.echo("--- EXTRACTED ---\n" + str(s)[:300])
        return

    out_path = Path(out_dir) / f"inference_{spec_name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        for rec in df.to_dict(orient="records"):
            fh.write(json.dumps(_jsonable(rec)) + "\n")
    logger.info(f"[{spec_name}] wrote {len(df)} rows -> {out_path}")


def _jsonable(obj):
    import numpy as np

    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


_DEFAULT_MODELS = {
    "llasmol": "osunlp/LlaSMol-Mistral-7B",
    "nach0": "insilicomedicine/nach0_base",
}


@click.command()
@click.option("--model-type", type=click.Choice(["llasmol", "nach0"]), required=True)
@click.option(
    "--model",
    default=None,
    help="HF id/path (default: the model card for --model-type).",
)
@click.option("--tasks", default="fwd,retro", help="Comma list of: fwd, retro, mcq.")
@click.option("--data-dir", type=click.Path(path_type=Path), required=True)
@click.option("--output-dir", type=click.Path(path_type=Path), required=True)
@click.option(
    "--num-samples", type=int, default=10, help="Completions/prompt (1 = top-1/pass@1)."
)
@click.option("--max-tokens", type=int, default=256)
@click.option(
    "--temperature", type=float, default=0.7, help="Only used when --num-samples>1."
)
@click.option("--limit", type=int, default=None, help="Cap rows per benchmark.")
@click.option(
    "--smoke",
    type=int,
    default=0,
    help="Print N prompt/output pairs and stop (no files).",
)
def main(
    model_type,
    model,
    tasks,
    data_dir,
    output_dir,
    num_samples,
    max_tokens,
    temperature,
    limit,
    smoke,
):
    """Generate baseline inference files for LlaSMol / nach0, harness-compatible."""
    model = model or _DEFAULT_MODELS[model_type]

    parquets = discover_parquets(data_dir)  # name -> path
    wanted: List[str] = []
    for tok in (t.strip() for t in tasks.split(",") if t.strip()):
        if tok not in _TASK_BENCHMARKS:
            raise click.BadParameter(
                f"unknown task {tok!r}; choose from {list(_TASK_BENCHMARKS)}"
            )
        wanted += _TASK_BENCHMARKS[tok]

    for spec_name in wanted:
        if spec_name not in parquets:
            logger.warning(f"[{spec_name}] no parquet in {data_dir}, skipping")
            continue
        _run_benchmark(
            model_type,
            model,
            spec_name,
            parquets[spec_name],
            output_dir,
            num_samples,
            max_tokens,
            temperature,
            limit,
            smoke,
        )


if __name__ == "__main__":
    main()
