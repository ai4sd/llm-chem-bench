import math
import os
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import torch
from loguru import logger
from rdkit import RDLogger

# Turn off RDKit logging
RDLogger.DisableLog("rdApp.*")


def seed_everything(seed: int):
    """
    Sets seed everywhere.
    """

    import random  # noqa: I001

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def initialise_torch_distributed():
    """
    Initialise distributed backend.
    """

    # Destroy process group to be able to set custom timeout | Inelegant solution haven't found an env variable when launching with torchrun
    if torch.distributed.is_initialized():
        logger.info("Destroying process_group")
        torch.distributed.destroy_process_group()

    logger.info(f"Initialised: {torch.distributed.is_initialized()}")
    if not torch.distributed.is_initialized():
        try:
            torch.distributed.init_process_group(
                backend="nccl" if torch.cuda.is_available() else "gloo",
                timeout=timedelta(
                    minutes=float(
                        os.getenv("TORCH_PROCESS_GROUP_TIMEOUT_IN_MINUTES", 45)
                    )
                ),
            )
            logger.info("Process group has been initialized successfully")
        except ValueError:
            logger.warning(
                "Initializing the process group from the environment was not possible!"
            )


def fail_safe_conditional_distributed_barrier(condition_fn: Callable[[], bool]) -> None:
    """Apply a distributed barrier in a fail-safe way.

    Args:
        condition_fn: callable to define condition for the barrier.
    """
    try:
        if condition_fn():
            logger.info("Distributed barrier applied")
            torch.distributed.barrier()
            logger.info("Barrier ended.")
    except ValueError:
        # NOTE: catching errors due to uninitialized distributed process group.
        # Never active when running without torchrun. In this case a barrier is never needed.
        logger.info("No distributed barrier applied")


def is_number(something: Any, finite: bool = True) -> bool:
    """Check whether something is convertible to a float

    Args:
        something: something to test for float casting.

    Returns:
        Whether or not it's a number
    """
    try:
        f = float(something)
        if finite and not math.isfinite(f):
            return False
        return True
    except (TypeError, ValueError):
        # TypeError covers None and containers, which are simply not numbers.
        return False


def build_logging_dir(args) -> Path:
    """Create and return a unique logging directory based on job parameters and SLURM ID."""
    slurm_job_id = os.getenv("SLURM_JOB_ID")
    log_dir = Path(args.output_dir) / (
        f"run_complen{args.max_completion_length}"
        f"_ngen{args.num_generations}"
        f"_nodes{args.n_nodes}_{slurm_job_id}"
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def load_ligand_dataset(path: str):
    """Load a ligand dataset from a tab-separated file and return a SMILES-to-None dictionary."""
    ligand_dataset = {}
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            smiles, *_ = line.split("\t")
            ligand_dataset[smiles] = None
    return ligand_dataset


def split_by_task(
    prompts: List[str],
    completions: List[str],
    ground_truths: List[Any],
    completion_ids: List[Any] = None,
) -> Dict[str, Dict[str, Any]]:
    """Split batch into retro/smiles/binding partitions + their indices."""

    task_completions = dict()
    if completion_ids is None:
        completion_ids = [None] * len(completions)

    for idx, (messages, completion, ground_truth, comp_ids) in enumerate(
        zip(prompts, completions, ground_truths, completion_ids)
    ):
        first_msg = messages[0]
        task_type = first_msg.get("task", "")

        if task_type == "":
            raise ValueError(f"Could not find a valid task for prompt: {first_msg}")

        if task_type not in task_completions:
            task_completions[task_type] = dict({
                "completions": list(),
                "indices": list(),
            })

        task_completions[task_type]["completions"].append(completion)
        task_completions[task_type]["indices"].append(idx)

        if task_type == "smiles_eval":
            if len(task_completions[task_type]) == 2:
                task_completions[task_type]["ground_truth"] = list()

            task_completions[task_type]["ground_truth"].append(ground_truth)

        elif task_type == "mqc":
            if len(task_completions[task_type]) == 2:
                task_completions[task_type]["ground_truth"] = list()
                task_completions[task_type]["prompts"] = list()
                task_completions[task_type]["completion_ids"] = list()
            task_completions[task_type]["ground_truth"].append(ground_truth)
            task_completions[task_type]["prompts"].append(messages)
            task_completions[task_type]["completion_ids"].append(comp_ids)

        elif task_type == "retro":
            if len(task_completions[task_type]) == 2:
                task_completions[task_type]["prompts"] = list()

            task_completions[task_type]["prompts"].append(messages)

        elif task_type == "forward_eval":
            if len(task_completions[task_type]) == 2:
                task_completions[task_type]["prompts"] = list()
                task_completions[task_type]["ground_truth"] = list()

            task_completions[task_type]["prompts"].append(messages)
            task_completions[task_type]["ground_truth"].append(ground_truth)

        elif task_type == "nmr_eval":
            if len(task_completions[task_type]) == 2:
                task_completions[task_type]["prompts"] = list()
                task_completions[task_type]["ground_truth"] = list()

            task_completions[task_type]["prompts"].append(messages)
            task_completions[task_type]["ground_truth"].append(ground_truth)

        elif task_type == "mol_gen_affinity":
            if len(task_completions[task_type]) == 2:
                task_completions[task_type]["binding_proteins"] = list()
                task_completions[task_type]["desired_properties"] = list()
                task_completions[task_type]["ground_truth"] = list()

            task_completions[task_type]["binding_proteins"].append(first_msg["protein"])
            task_completions[task_type]["desired_properties"].append(
                first_msg["desired_properties"]
            )
            task_completions[task_type]["ground_truth"].append(ground_truth)

        else:
            raise ValueError(f"Unrecognised task {task_type}")

    return task_completions
