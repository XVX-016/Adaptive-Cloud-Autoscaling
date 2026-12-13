"""Observation wrappers for the generalisation ablation (task 28)."""

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

VARIANTS = ("base", "no_time", "plus")


def observation_dim(variant: str) -> int:
    """Return the observation size for a variant name."""
    if variant == "base":
        return 5
    if variant == "no_time":
        return 4
    if variant == "plus":
        return 9
    raise ValueError(f"Unknown observation variant: {variant}")


class ObsVariantWrapper(gym.ObservationWrapper):
    """Rewrite the 5D base observation into a variant.

    base:    [cpu, queue, vms, time_of_day, trend]
    no_time: base without time_of_day (4 dims)
    plus:    base + pending VMs normalised + previous action one-hot (9 dims)
    """

    def __init__(self, env: gym.Env, variant: str = "base") -> None:
        """Wrap env and set the variant observation space."""
        super().__init__(env)
        self.variant = str(variant)
        dim = observation_dim(self.variant)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(dim,), dtype=np.float32
        )
        self._prev_action: int = 1

    def _pending_norm(self) -> float:
        """Return pending scale-ups normalised by the startup delay."""
        env = self.env.unwrapped
        startup_delay = max(1, int(getattr(env, "startup_delay", 1)))
        pending = len(getattr(env, "pending_vms", []))
        return float(np.clip(pending / startup_delay, 0.0, 1.0))

    def observation(self, obs: np.ndarray) -> np.ndarray:
        """Return the base observation rewritten for this variant."""
        base = np.asarray(obs, dtype=np.float32)
        if self.variant == "base":
            return base.copy()
        if self.variant == "no_time":
            return base[np.array([0, 1, 2, 4])].astype(np.float32)
        one_hot = np.zeros(3, dtype=np.float32)
        one_hot[int(self._prev_action) % 3] = 1.0
        return np.concatenate(
            [base, np.array([self._pending_norm()], dtype=np.float32), one_hot]
        ).astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the inner env, the previous action, and return the variant obs."""
        obs, info = self.env.reset(seed=seed, options=options)
        self._prev_action = 1
        return self.observation(obs), info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Step the inner env, then report the action and the variant obs."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._prev_action = int(action)
        return self.observation(obs), reward, terminated, truncated, info


def make_obs_variant(env: gym.Env, variant: str = "base") -> gym.Env:
    """Wrap env with the named observation variant."""
    return ObsVariantWrapper(env, variant=variant)
