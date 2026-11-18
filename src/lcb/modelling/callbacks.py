"""Trainer callbacks.

`GRPOTrainerCallback` mirrors the per-step GRPO metrics that TRL logs into a CSV
next to the run, so a run can be plotted or compared without a tracking server.
"""

import csv
import os
import time
from pathlib import Path

from transformers import TrainerCallback
from trl import GRPOConfig


class GRPOTrainerCallback(TrainerCallback):
    """A callback to track the training metrics for GRPO"""

    def __init__(self, output_file: str, grpo_config: GRPOConfig):
        """
        Initialize callback for GRPO training
        Args:
            output_file: Filename for output of logger
            grpo_config: Config object containing information on GRPO training
        """
        self.output_file = output_file
        self.grpo_cfg = grpo_config
        # Only the global rank-0 process writes this file. All ranks log identical
        # (reduced) metrics, so a single writer avoids cross-rank FileLock contention.
        self.is_writer = int(os.environ.get("RANK", "0")) == 0
        if self.is_writer and not Path(self.output_file).exists():
            with Path(self.output_file).open(mode="w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "step",
                    "timestamp",
                    "epoch",
                    "loss",
                    "grad_norm",
                    "learning_rate",
                    "num_tokens",
                    "num_completions",
                    "completions/mean_length",
                    "completions/min_length",
                    "completions/max_length",
                    "completions/min_terminated_length",
                    "completions/max_terminated_length",
                    "reward",
                    "reward_std",
                    "rewards/reward_len/mean",
                    "rewards/reward_len/std",
                    "frac_reward_zero_std",
                    "clip_ratio/low_mean",
                    "clip_ratio/low_min",
                    "clip_ratio/high_mean",
                    "clip_ratio/high_max",
                    "clip_ratio/region_mean",
                    "kl_divergence",
                ])

    def on_log(self, args, state, control, logs=None, **kwargs):
        """
        Runs on every logging step

        Args:
            state: training state.
            control: training controller.
            logs : dictionary of current training metrics to log.

        Returns:
            control
        """

        logs = logs or {}
        _, _ = args, kwargs

        if not self.is_writer:
            return control

        def _to_py(v):
            if isinstance(v, float) or isinstance(v, str):
                return v
            else:
                return v.item()

        global_step = state.global_step
        timestamp = int(time.time())
        epoch = _to_py(logs.get("epoch", ""))
        loss = _to_py(logs.get("loss", ""))
        grad_norm = _to_py(logs.get("grad_norm", ""))
        learning_rate = _to_py(logs.get("learning_rate", ""))
        num_tokens = _to_py(logs.get("num_tokens", ""))

        completions_mean_length = _to_py(logs.get("completions/mean_length", ""))
        completions_min_length = _to_py(logs.get("completions/min_length", ""))
        completions_max_length = _to_py(logs.get("completions/max_length", ""))
        completions_min_terminated_length = _to_py(
            logs.get("completions/min_terminated_length", "")
        )
        completions_max_terminated_length = _to_py(
            logs.get("completions/max_terminated_length", "")
        )

        reward = _to_py(logs.get("reward", ""))
        reward_std = _to_py(logs.get("reward_std", ""))
        reward_len_mean = _to_py(logs.get("rewards/reward_len/mean", ""))
        reward_len_std = _to_py(logs.get("rewards/reward_len/std", ""))
        frac_reward_zero_std = _to_py(logs.get("frac_reward_zero_std", ""))

        clip_ratio_low_mean = _to_py(logs.get("clip_ratio/low_mean", ""))
        clip_ratio_low_min = _to_py(logs.get("clip_ratio/low_min", ""))
        clip_ratio_high_mean = _to_py(logs.get("clip_ratio/high_mean", ""))
        clip_ratio_high_max = _to_py(logs.get("clip_ratio/high_max", ""))
        clip_ratio_region_mean = _to_py(logs.get("clip_ratio/region_mean", ""))

        kl_divergence = _to_py(logs.get("kl_divergence", logs.get("kl", "")))

        with Path(self.output_file).open(mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                global_step,
                timestamp,
                epoch,
                loss,
                grad_norm,
                learning_rate,
                num_tokens,
                self.grpo_cfg.num_generations,
                completions_mean_length,
                completions_min_length,
                completions_max_length,
                completions_min_terminated_length,
                completions_max_terminated_length,
                reward,
                reward_std,
                reward_len_mean,
                reward_len_std,
                frac_reward_zero_std,
                clip_ratio_low_mean,
                clip_ratio_low_min,
                clip_ratio_high_mean,
                clip_ratio_high_max,
                clip_ratio_region_mean,
                kl_divergence,
            ])
        return control
