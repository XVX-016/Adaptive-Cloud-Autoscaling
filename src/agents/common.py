"""Shared utilities, environment factories, and evaluation callback for RL agents."""

import copy
import csv
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.env.autoscale_env import AutoscaleEnv
from src.eval.rollout import evaluate_policy


def set_global_seeds(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(
    config: dict[str, Any],
    seed: int,
    mode: str = "train",
    safety: bool = True,
) -> AutoscaleEnv:
    """Create a raw AutoscaleEnv, optionally disabling the SLA penalty."""
    cfg = copy.deepcopy(config)
    cfg["seed"] = int(seed)
    if not safety:
        cfg["reward"]["w_sla"] = 0.0
    env = AutoscaleEnv(config=cfg, mode=mode)
    env.reset(seed=seed)
    return env


def make_train_env(
    config: dict[str, Any],
    seed: int,
    mode: str = "train",
    safety: bool = True,
) -> VecNormalize:
    """Create a DummyVecEnv wrapped in VecNormalize(norm_obs=False, norm_reward=True)."""

    def _init() -> Monitor:
        return Monitor(make_env(config, seed=seed, mode=mode, safety=safety))

    vec_env = DummyVecEnv([_init])
    return VecNormalize(vec_env, norm_obs=False, norm_reward=True)


def run_tag(
    algo: str,
    seed: int,
    safety: bool,
    stable: bool = False,
    model_suffix: str = "_stable",
) -> str:
    """Build standardized run identifier for logs and model checkpoints."""
    suffix = "" if safety else "_nosafety"
    if stable:
        suffix += model_suffix
    return f"{algo}_seed{seed}{suffix}"


class SlaEvalCallback(BaseCallback):
    """Evaluate policy on raw env at fixed intervals and log reward and SLA % to CSV."""

    def __init__(
        self,
        config: dict[str, Any],
        eval_seeds: list[int],
        eval_freq: int,
        log_path: str | Path,
        mode: str = "train",
        verbose: int = 0,
    ) -> None:
        """Initialize evaluation callback with raw env factory and CSV logger."""
        super().__init__(verbose=verbose)
        self.config = config
        self.eval_seeds = [int(s) for s in eval_seeds]
        self.eval_freq = int(eval_freq)
        self.log_path = Path(log_path)
        self.mode = mode
        self._last_eval_step = 0

    def _on_training_start(self) -> None:
        """Create log directory and write CSV header."""
        os.makedirs(self.log_path.parent, exist_ok=True)
        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestep", "mean_reward", "sla_violation_pct"])

    def _on_step(self) -> bool:
        """Run evaluation every eval_freq timesteps and append metrics to CSV."""
        if self.num_timesteps - self._last_eval_step < self.eval_freq:
            return True
        self._last_eval_step = self.num_timesteps

        df = evaluate_policy(
            env_factory=lambda m: make_env(
                self.config, seed=self.eval_seeds[0], mode=m, safety=True
            ),
            policy=self.model,
            seeds=self.eval_seeds,
            mode=self.mode,
        )
        mean_row = df[df["seed"] == "mean"].iloc[0]
        mean_reward = float(mean_row["total_reward"])
        sla_pct = float(mean_row["sla_violation_pct"])

        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([self.num_timesteps, mean_reward, sla_pct])

        return True
