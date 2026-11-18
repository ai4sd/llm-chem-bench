#!/usr/bin/env python
"""Uniformly average the last N checkpoints of a training run.

Takes a run directory containing `checkpoint-<step>` subdirectories, averages
the weights of the N most recent ones and writes the result as a single
HuggingFace model directory (plus the tokenizer of the newest checkpoint).

This is the step between the supervised stages: stage 2 starts from the average
of the last 3 stage-1 checkpoints, and stage 3 from the average of the last 5
stage-2 checkpoints, which is what the `checkpoint-merged-<N>` paths in
configs/stage2_nmr_sft.yaml and configs/stage3_grpo_chem.yaml refer to.

    python scripts/merge_last_checkpoints.py <run_dir> <run_dir>/checkpoint-merged-3 -n 3

Checkpoints are summed in float32 one at a time, so only two state dicts are
held in memory at once; the output is cast back to `--dtype` (bfloat16 by
default, matching the training runs).
"""

import argparse
import re
from pathlib import Path

import torch
from loguru import logger
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def latest_checkpoints(run_dir: Path, n: int) -> list[Path]:
    """Return up to `n` most recent `checkpoint-<step>` dirs, sorted by step."""
    ckpts = [
        (int(m.group(1)), p)
        for p in run_dir.glob("checkpoint-*")
        if (m := re.fullmatch(r"checkpoint-(\d+)", p.name)) and p.is_dir()
    ]
    if not ckpts:
        raise SystemExit(f"No checkpoint-<step> dirs found in {run_dir}")
    ckpts.sort()
    return [p for _, p in ckpts[-n:]]


def main():
    """Average the last N checkpoints of a run into one model directory."""
    ap = argparse.ArgumentParser(
        description="Uniformly average the latest checkpoints of a run."
    )
    ap.add_argument(
        "run_dir", type=Path, help="Run dir containing checkpoint-<step> subdirs"
    )
    ap.add_argument("output_dir", type=Path, help="Where to write the merged model")
    ap.add_argument(
        "-n", "--num", type=int, default=5, help="Max checkpoints to merge (default 5)"
    )
    ap.add_argument(
        "--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"]
    )
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    ckpts = latest_checkpoints(args.run_dir, args.num)
    logger.info(f"Merging {len(ckpts)} checkpoints: {[p.name for p in ckpts]}")

    # Accumulate a running sum so only two state dicts sit in memory at once.
    logger.info(f"Loading {ckpts[0].name}")
    model = AutoModelForCausalLM.from_pretrained(ckpts[0], torch_dtype=torch.float32)
    merged = {k: v.clone() for k, v in model.state_dict().items()}

    for ckpt in ckpts[1:]:
        logger.info(f"Loading {ckpt.name}")
        sd = AutoModelForCausalLM.from_pretrained(
            ckpt, torch_dtype=torch.float32
        ).state_dict()
        for k in tqdm(merged, desc=ckpt.name):
            merged[k] += sd[k]

    for k in merged:
        merged[k] = (merged[k] / len(ckpts)).to(dtype)

    model.load_state_dict(merged)
    model.to(dtype)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving merged model to {args.output_dir}")
    model.save_pretrained(args.output_dir)
    AutoTokenizer.from_pretrained(ckpts[-1]).save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
