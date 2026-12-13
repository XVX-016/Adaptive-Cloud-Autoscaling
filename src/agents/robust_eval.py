"""Evaluation callback that matches a robust run's observation variant."""

import csv
import os
from pathlib import Path
from typing import Any

from stable_baselines3.common.callbacks import BaseCallback

from src.agents.common import make_env
from src.agents.obs_variants import make_obs_variant
from src.eval.rollout import evaluate_policy


class VariantEvalCallback(BaseCallback):
    """Log reward and SLA % on a raw env wrapped with the same variant."""

    def __init__(
        self,
        config: dict[str, Any],
        eval_seeds: list[int],
        eval_freq: int,
        log_path: str | Path,
        variant: str,
        verbose: int = 0,
    ) -> None:
        """Store config, seeds, and the observation variant name."""
        super().__init__(verbose=verbose)
        self.config = config
        self.eval_seeds = [int(s) for s in eval_seeds]
        self.eval_freq = int(eval_freq)
        self.log_path = Path(log_path)
        self.variant = variant
        self._last_eval_step = 0

    def _on_training_start(self) -> None:
        """Create the log directory and write the CSV header."""
        os.makedirs(self.log_path.parent, exist_ok=True)
        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["timestep", "mean_reward", "sla_violation_pct"])

    def _eval_env(self, mode: str) -> Any:
        """Build the raw evaluation env with the run's observation variant."""
        return make_obs_variant(
            make_env(self.config, seed=self.eval_seeds[0], mode=mode, safety=True),
            variant=self.variant,
        )

    def _on_step(self) -> bool:
        """Evaluate every eval_freq steps and append one CSV row."""
        if self.num_timesteps - self._last_eval_step < self.eval_freq:
            return True
        self._last_eval_step = self.num_timesteps

        df = evaluate_policy(
            env_factory=self._eval_env,
            policy=self.model,
            seeds=self.eval_seeds,
            mode="train",
        )
        mean_row = df[df["seed"] == "mean"].iloc[0]
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    self.num_timesteps,
                    float(mean_row["total_reward"]),
                    float(mean_row["sla_violation_pct"]),
                ]
            )
        return True
