#!/usr/bin/env python
"""Supervised fine-tuning for stages 1 and 2 (torchrun-compatible).

Fine-tunes a causal LM on the chemistry task mixture with the Number Token Loss
auxiliary term, using the project chat template. Takes a single YAML or JSON
config (see configs/stage1_sft.yaml, configs/stage2_nmr_sft.yaml)::

    torchrun --nproc-per-node=4 scripts/train_sft.py configs/stage1_sft.yaml
"""

import importlib.resources
import os
import sys
from pathlib import Path

import torch
import yaml
from accelerate import PartialState
from loguru import logger
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser
from transformers.integrations import TensorBoardCallback

from lcb.args import ModelArguments, NTLTrainingArguments
from lcb.data import load_data
from lcb.modelling.ntl import initialise_loss_func
from lcb.modelling.trainer import NTLTrainerLogging
from lcb.utils import (
    fail_safe_conditional_distributed_barrier,
    initialise_torch_distributed,
    seed_everything,
)

local_rank = int(os.environ.get("LOCAL_RANK", 0))
device_string = PartialState().process_index
if local_rank != 0:
    # Remove all log handlers in non-master processes.
    logger.remove()


def main():
    """Train Granite model."""

    logger.info("Starting")

    # Initialise torch.distributed if not run with torchrun
    initialise_torch_distributed()

    # Parse model and training arguments. Support for JSON/YAML config files.
    logger.info("Parsing configs.")
    parser = HfArgumentParser((ModelArguments, NTLTrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith((".json", ".yaml", ".yml")):
        config_file = sys.argv[1]
        if config_file.endswith(".json"):
            model_args, training_args = parser.parse_json_file(
                json_file=config_file, allow_extra_keys=True
            )
        else:
            with Path(config_file).open("r") as f:
                config_dict = yaml.safe_load(f)
            model_args, training_args = parser.parse_dict(
                config_dict, allow_extra_keys=True
            )
    else:
        model_args, training_args = parser.parse_args_into_dataclasses()

    seed_everything(training_args.seed)

    fail_safe_conditional_distributed_barrier(
        lambda: (
            (local_rank > 0) and ("zero3" not in str(training_args.deepspeed))
        )  # Exception: Zero3 -> hangs on barrier
    )  # Only load and process model/data for local rank 0 -> All others load from cache.

    output_dir = Path(training_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if local_rank == 0:
        logger.add(output_dir / "training.log", level="INFO", rotation="1 MB")

    # Flash attention requires fp16 or bf16 usage
    if model_args.attn_implementation == "flash_attention_2":
        if not training_args.bf16 and not training_args.fp16:
            logger.warning(
                "Unable to use Flash Attention 2.0, need to set bf16 or fp16 to True. Will fall back on default attention mechanism of model instead."
            )
            model_args.attn_implementation = None
        elif training_args.fp16:
            torch.set_default_dtype(torch.float16)
        elif training_args.bf16:
            torch.set_default_dtype(torch.bfloat16)

    logger.info(f"Attention implementation set: {model_args.attn_implementation}")

    # Instantiate the custom tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    tokenizer.padding_side = (
        "left" if training_args.predict_with_generate else tokenizer.padding_side
    )

    # The project chat template ships with the package, so this works from any cwd.
    # It references `bos_token`, which transformers supplies when rendering.
    tokenizer.chat_template = (
        importlib.resources
        .files("lcb")
        .joinpath("resources/chat_template.jinja")
        .read_text()
    )
    tokenizer.add_tokens([
        "<|start_of_role|>",
        "<|end_of_role|>",
        "<think>",
        "</think>",
        "<smiles>",
        "</smiles>",
    ])

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        attn_implementation=model_args.attn_implementation,
        use_cache=False,
    )
    model.resize_token_embeddings(len(tokenizer))
    loss_func = initialise_loss_func(model, tokenizer, training_args)

    # Loading data
    train_dataset = load_data(training_args)

    fail_safe_conditional_distributed_barrier(
        lambda: (
            local_rank == 0
            and torch.cuda.is_available()
            and ("zero3" not in str(training_args.deepspeed))
        )  # All process rejoin
    )

    logger.info(
        f"Attention implementation that will be used: {model.model.config._attn_implementation}"
    )
    logger.info(
        f"Model: {model_args.model_name_or_path} successfully initialised for rank: {device_string}."
    )
    trainer = NTLTrainerLogging(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        compute_loss_func=loss_func,
        callbacks=[
            TensorBoardCallback(),
        ],
    )

    fail_safe_conditional_distributed_barrier(
        lambda: True and ("zero3" not in str(training_args.deepspeed))
    )  # Synchronise all ranks before starting training

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)


if __name__ == "__main__":
    main()
