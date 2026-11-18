import csv
import json
import os
import statistics
import time
from functools import partial
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
from loguru import logger
from torch import nn
from trl import GRPOTrainer, SFTTrainer

from lcb.modelling.callbacks import GRPOTrainerCallback
from lcb.modelling.oracle_binding import (
    create_reward_function as create_reward_function_binding,
)
from lcb.modelling.oracle_forward_proxy import create_forward_proxy
from lcb.modelling.oracle_synthesizability import (
    create_reward_function as create_reward_function_synthesizability,
)
from lcb.modelling.reward_nmr import nmr_reward_func
from lcb.modelling.reward_tasks import (
    binding_reward_func,
    forward_reaction_center_reward_func,
    forward_smiles_reward_func,
    mqc_reward,
    retro_reward_func,
    smiles_reward_func,
)
from lcb.predictors.hose import HOSEShiftPredictor
from lcb.utils import build_logging_dir, load_ligand_dataset, split_by_task

_is_main = int(os.environ.get("RANK", "0")) == 0  # global rank, not LOCAL_RANK

TASK_REWARD_HEADER = ["step", "timestamp", "task", "count", "mean", "std", "min", "max"]


def summarise_task_rewards(
    step: int, timestamp: int, per_task: Dict[str, List[float]]
) -> List[list]:
    """Build one CSV row of reward stats per task. std is population std (0 for n<2)."""
    rows = []
    for task, rewards in per_task.items():
        if not rewards:
            continue
        rows.append([
            step,
            timestamp,
            task,
            len(rewards),
            statistics.fmean(rewards),
            statistics.pstdev(rewards) if len(rewards) > 1 else 0.0,
            min(rewards),
            max(rewards),
        ])
    return rows


def reduce_task_reward_rows(
    step: int,
    timestamp: int,
    per_task: Dict[str, List[float]],
    task_names: List[str],
    device: torch.device,
) -> Optional[List[list]]:
    """Global (all-rank) version of summarise_task_rewards.

    All-reduces per-task (count, sum, sumsq, min, max) across ranks so the logged
    stats cover the WHOLE batch, not just rank 0's shard. EVERY rank must call this
    (it runs collectives); only rank 0 gets rows back, other ranks get None. std is
    population std, matching summarise_task_rewards. Cost is 3 all-reduces of a few
    scalars per task -- negligible next to the gradient all-reduce every step.

    task_names is a FIXED, identical-order list on all ranks (a rank missing a task
    just contributes count 0), so the reduced tensors line up.
    """
    t = len(task_names)
    sums = torch.zeros(t, 3, device=device)  # count, sum, sumsq
    tmin = torch.full((t,), float("inf"), device=device)
    tmax = torch.full((t,), float("-inf"), device=device)
    for i, name in enumerate(task_names):
        r = per_task.get(name)
        if not r:
            continue
        v = torch.tensor(r, dtype=torch.float32, device=device)
        sums[i, 0] = v.numel()
        sums[i, 1] = v.sum()
        sums[i, 2] = (v * v).sum()
        tmin[i] = v.min()
        tmax[i] = v.max()

    dist.all_reduce(sums, op=dist.ReduceOp.SUM)
    dist.all_reduce(tmin, op=dist.ReduceOp.MIN)
    dist.all_reduce(tmax, op=dist.ReduceOp.MAX)

    if int(os.environ.get("RANK", "0")) != 0:
        return None

    sums, tmin, tmax = sums.cpu(), tmin.cpu(), tmax.cpu()
    rows = []
    for i, name in enumerate(task_names):
        n = int(sums[i, 0].item())
        if n <= 0:
            continue
        mean = sums[i, 1].item() / n
        var = max(0.0, sums[i, 2].item() / n - mean * mean)
        rows.append([
            step,
            timestamp,
            name,
            n,
            mean,
            var**0.5 if n > 1 else 0.0,
            tmin[i].item(),
            tmax[i].item(),
        ])
    return rows


class NTLTrainerLogging(SFTTrainer):
    """Custom Trainer with configurable loss logging frequency."""

    def __init__(self, *args, **kwargs):
        """Init for Trainer"""
        super().__init__(*args, **kwargs)
        self.loss_accumulator = {"Loss": [], "CE": [], "NTL": []}

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        return_outputs: bool = False,
        num_items_in_batch: Optional[torch.Tensor] = None,
    ):
        """Compute loss and accumulate for logging."""

        loss, outputs = super().compute_loss(
            model,
            inputs,
            return_outputs=True,
            num_items_in_batch=num_items_in_batch,
        )

        # Accumulate losses
        total_loss = loss[0]
        self.loss_accumulator["Loss"].append(loss[0].sum().item())
        self.loss_accumulator["CE"].append(loss[1].sum().item())
        self.loss_accumulator["NTL"].append(loss[2].sum().item())

        # Log averaged losses every N steps
        if (
            self.state.global_step > 0
            and self.state.global_step % self.args.logging_steps == 0
        ):
            avg_losses = {
                f"train/{k}": sum(v) / len(v) for k, v in self.loss_accumulator.items()
            }
            self.log(avg_losses)

            # Clear accumulator
            self.loss_accumulator = {k: [] for k in self.loss_accumulator.keys()}

        return (total_loss, outputs) if return_outputs else total_loss


def create_grpo_trainer(train_dataset, tokenizer, model, training_args):
    """
    This function initializes a GRPO trainer object and return it to the calling function.
    It alaso creates the GRPOCOnfig object based on the hyperparameters specified in the
    config file.

    Args:
        train_dataset (Dataset): The training dataset
        tokenizer (AutoTokenizer): A tokenizer object (AutoTokenizer)
        model (AutoModelForCausalLM): The model that will be trained using GRPO
    """

    logging_dir = build_logging_dir(training_args)
    completions_log_path = logging_dir / "completions.jsonl"
    task_rewards_path = logging_dir / "task_rewards.csv"
    if _is_main and not task_rewards_path.exists():
        with task_rewards_path.open(mode="w", newline="") as f:
            csv.writer(f).writerow(TASK_REWARD_HEADER)

    if training_args.use_protein_binding:
        protein_binding_affinity_pred = create_reward_function_binding(
            model_path=training_args.protein_binding_model
        )
        synthesizability_pred = create_reward_function_synthesizability(
            model_path=training_args.synthesizability_model
        )
        ligand_dataset = load_ligand_dataset(training_args.protein_database)

        binding_reward = partial(
            binding_reward_func,
            protein_binding_affinity_pred=protein_binding_affinity_pred,
            ligand_dataset=ligand_dataset,
            synthesizability_pred=synthesizability_pred,
            synthesizability_threshold=training_args.synthesizability_threshold,
        )

    else:
        # reward_functions entries are called as f(**task_content), so the no-op
        # has to accept keyword arguments too.
        def binding_reward(*_args, **_kwargs):
            """Return a flat zero reward when the binding oracles are disabled."""
            return 0

    forward_proxy_predict = create_forward_proxy(
        model_path=training_args.forward_proxy_model_path,
        num_beams=training_args.forward_proxy_num_beams,
        max_input_length=training_args.forward_proxy_max_input_length,
        max_target_length=training_args.forward_proxy_max_target_length,
    )

    if training_args.use_route_diversity_retro_reward:
        from lcb.modelling.reward_retro_route_diversity import make_route_reward

        retro_reward = make_route_reward(
            forward_proxy_predict,
            num_generations=training_args.num_generations,
        )
    else:
        retro_reward = partial(
            retro_reward_func,
            forward_proxy_predict=forward_proxy_predict,
        )

    if training_args.forward_reward == "reaction_center":
        forward_reward = forward_reaction_center_reward_func
    elif training_args.forward_reward == "smiles_similarity":
        forward_reward = forward_smiles_reward_func
    else:
        raise ValueError(f"Unknown forward_reward: {training_args.forward_reward!r}")

    reward_functions = {
        "smiles_eval": smiles_reward_func,
        "forward_eval": forward_reward,
        "retro": retro_reward,
        "mol_gen_affinity": binding_reward,
        "mqc": partial(mqc_reward, eos_token_id=tokenizer.eos_token_id),
    }

    if training_args.nmr_reward == "smiles_similarity":
        # ablation: score nmr_eval on plain SMILES similarity, ignoring the spectrum.
        # nmr_eval task_content also carries `prompts`; swallow it.
        reward_functions["nmr_eval"] = lambda completions, ground_truth, **_: (
            smiles_reward_func(ground_truth, completions)
        )
    elif training_args.nmr_reward == "nmr":
        if not training_args.nmr_hose_db_path:
            raise ValueError(
                "nmr_reward='nmr' requires nmr_hose_db_path to point at the HOSE-code "
                "database (hose_code_db.pkl); see the asset table in the README."
            )
        nmr_predictor = HOSEShiftPredictor(
            nmr_database_path=training_args.nmr_hose_db_path
        )
        reward_functions["nmr_eval"] = partial(nmr_reward_func, predictor=nmr_predictor)
    else:
        raise ValueError(f"Unknown nmr_reward: {training_args.nmr_reward!r}")

    # late-bound trainer ref (needed for global_step inside reward_acc) + dedup guard
    trainer_ref: dict = {}
    last_logged = {"step": -1}
    log_every = max(1, training_args.completions_log_steps)
    # fixed, identical-order task universe so per-rank reward aggregates align in the
    # all-reduce (a rank missing a task in its shard just contributes count 0).
    all_task_names = sorted(reward_functions.keys())

    def reward_acc(completions, ground_truth, prompts, **kwargs):
        tasks = split_by_task(
            prompts, completions, ground_truth, kwargs.get("completion_ids")
        )

        # one reward per completion, in the ORIGINAL batch order
        ordered_rewards = [0.0] * len(completions)
        per_task_rewards: Dict[str, List[float]] = {}

        for task_name, task_content in tasks.items():
            idxs = task_content.pop("indices")
            task_rewards = [
                float(r) for r in reward_functions[task_name](**task_content)
            ]
            per_task_rewards[task_name] = task_rewards
            for i, r in zip(idxs, task_rewards):
                ordered_rewards[i] = r

        trainer = trainer_ref.get("t")
        step = trainer.state.global_step if trainer is not None else 0
        now = int(time.time())

        # per-task reward stats. When distributed, reduce across ALL ranks so the logged
        # stats cover the whole batch (not just rank 0's shard); the collective must run
        # on every rank, so this sits OUTSIDE the `_is_main` guard. Falls back to rank-0
        # local stats for single-process runs.
        use_dist = (
            dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        )
        rows = None
        if use_dist:
            device = (
                torch.device("cuda", torch.cuda.current_device())
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
            try:
                rows = reduce_task_reward_rows(
                    step, now, per_task_rewards, all_task_names, device
                )
            except Exception as e:  # never hang or crash training on a logging error
                if _is_main:
                    logger.warning(f"global task reward reduce failed, skipping: {e}")
        elif _is_main:
            rows = summarise_task_rewards(step, now, per_task_rewards)

        if _is_main:
            if rows:
                try:
                    with task_rewards_path.open(mode="a", newline="") as f:
                        csv.writer(f).writerows(rows)
                except OSError as e:
                    logger.warning(f"task reward log write failed, skipping: {e}")

            bucket = (
                step // log_every
            )  # global_step jumps by steps_per_generation between calls
            if bucket != last_logged["step"]:
                last_logged["step"] = bucket
                try:
                    # all rollouts sharing the first prompt (one GRPO group = one prompt)
                    first = json.dumps(prompts[0], sort_keys=True)
                    group = [
                        i
                        for i, p in enumerate(prompts)
                        if json.dumps(p, sort_keys=True) == first
                    ]
                    with completions_log_path.open(mode="a") as f:
                        f.write(
                            json.dumps({
                                "step": step,
                                "prompt": prompts[0],
                                "ground_truth": ground_truth[group[0]],
                                "generations": [
                                    {
                                        "completion": completions[i],
                                        "reward": ordered_rewards[i],
                                    }
                                    for i in group
                                ],
                            })
                            + "\n"
                        )
                except OSError as e:
                    logger.warning(f"completion log write failed, skipping: {e}")

        return ordered_rewards

    slurm_job_id = os.getenv("SLURM_JOB_ID")
    metrics_file = (
        logging_dir / f"training_metrics_complen{training_args.max_completion_length}"
        f"_ngen{training_args.num_generations}_{slurm_job_id}.csv"
    )

    tracker = GRPOTrainerCallback(
        output_file=str(metrics_file),
        grpo_config=training_args,
    )

    # Forward enable_thinking to apply_chat_template during generation. The template
    # leaves <think> open unless enable_thinking is explicitly False, so setting it
    # true here makes the reasoning behaviour MQC needs explicit and controllable.
    if training_args.chat_template_kwargs is None:
        training_args.chat_template_kwargs = {}
    training_args.chat_template_kwargs.setdefault(
        "enable_thinking", training_args.enable_thinking
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_acc,
        args=training_args,
        train_dataset=train_dataset,
    )
    trainer.add_callback(tracker)
    trainer_ref["t"] = trainer

    return trainer, logging_dir
