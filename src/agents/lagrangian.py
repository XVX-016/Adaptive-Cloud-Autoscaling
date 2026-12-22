"""Lagrangian PPO reward wrapper and dual-variable callback."""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


@dataclass
class LagrangianState:
    """Mutable state for the Lagrangian multiplier."""

    lam: float = 0.0
    sla_limit: float = 0.05
    lr: float = 0.05
    clip_min: float = 0.0
    clip_max: float = 20.0

    def update(self, sla_frac: float) -> float:
        """Update lambda from the measured SLA violation fraction and clip."""
        next_lam = self.lam + self.lr * (float(sla_frac) - self.sla_limit)
        self.lam = float(np.clip(next_lam, self.clip_min, self.clip_max))
        return self.lam


class LagrangianRewardWrapper(gym.Wrapper):
    """Replace the fixed SLA penalty with ``lambda * sla_violation``."""

    def __init__(self, env: gym.Env, state: LagrangianState) -> None:
        """Wrap an environment with a shared LagrangianState."""
        super().__init__(env)
        self.state = state

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Step the inner env and swap fixed SLA penalty for lambda * flag."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        sla_flag = int(info.get("sla_violation", 0))
        base_env = self.env.unwrapped
        fixed_sla_term = (
            float(getattr(base_env, "w_sla", 0.0))
            * sla_flag
            * float(getattr(base_env, "sla_penalty", 0.0))
        )
        new_reward = float(reward) + fixed_sla_term - (self.state.lam * sla_flag)
        return obs, new_reward, terminated, truncated, info


class LagrangianCallback(BaseCallback):
    """Update lambda every ``update_interval`` steps and log to CSV."""

    def __init__(
        self,
        state: LagrangianState,
        update_interval: int = 2048,
        log_path: str | Path | None = None,
        verbose: int = 0,
    ) -> None:
        """Initialize the Lagrangian dual-update callback."""
        super().__init__(verbose)
        self.state = state
        self.update_interval = int(update_interval)
        self.log_path = Path(log_path) if log_path is not None else None
        self._sla_buffer: list[int] = []
        self._steps_since_update: int = 0

    def _on_training_start(self) -> None:
        """Create the CSV log file with header if a log path was provided."""
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["timesteps", "sla_frac", "lambda"])

    def _on_step(self) -> bool:
        """Collect per-step SLA flags and update lambda on interval."""
        infos = self.locals.get("infos", [])
        for info in infos:
            if "sla_violation" in info:
                self._sla_buffer.append(int(info["sla_violation"]))
        self._steps_since_update += max(1, len(infos))

        if self._steps_since_update >= self.update_interval and self._sla_buffer:
            sla_frac = float(np.mean(self._sla_buffer))
            lam = self.state.update(sla_frac)
            if self.log_path is not None:
                with open(self.log_path, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(
                        [int(self.num_timesteps), f"{sla_frac:.6f}", f"{lam:.6f}"]
                    )
            self._sla_buffer.clear()
            self._steps_since_update = 0
        return True
