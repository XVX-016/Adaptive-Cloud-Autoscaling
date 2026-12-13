"""Randomised-workload environment wrapper for generalisation training."""

from typing import Any

import gymnasium as gym
import numpy as np

from src.env.autoscale_env import AutoscaleEnv

PATH_PARAMS = (
    "base_rate",
    "cycle_amplitude",
    "cycle_period",
    "spike_prob",
    "spike_magnitude",
    "spike_duration",
)
INT_PARAMS = {"cycle_period", "spike_duration"}
RANDOMIZED_MODES = ("randomized",)


def check_training_seed(seed: int, config: dict[str, Any]) -> None:
    """Assert a workload seed is not a reserved evaluation seed."""
    eval_seeds = {int(s) for s in config.get("train", {}).get("eval_seeds", [])}
    assert int(seed) not in eval_seeds, (
        f"Seed {int(seed)} is a reserved evaluation seed {sorted(eval_seeds)}; "
        "it must never be used for training"
    )


def sample_workload_params(
    config: dict[str, Any], rng: np.random.Generator
) -> dict[str, Any]:
    """Draw one workload parameter set uniformly from 'randomized_train'."""
    ranges = config["randomized_train"]
    params: dict[str, Any] = {}
    for name in PATH_PARAMS:
        low, high = (float(v) for v in ranges[name])
        value = float(rng.uniform(low, high))
        params[name] = int(round(value)) if name in INT_PARAMS else value
    return params


def resolve_workload_params(config: dict[str, Any], mode: str) -> dict[str, Any]:
    """Return fixed workload parameters for 'train', 'unseen' or 'heldout:<name>'."""
    wl = config["workload"]
    if mode == "train":
        return {name: wl[name] for name in PATH_PARAMS}
    if mode == "unseen":
        return {
            "base_rate": wl["base_rate"],
            "cycle_amplitude": wl["unseen_cycle_amplitude"],
            "cycle_period": wl["unseen_cycle_period"],
            "spike_prob": wl["unseen_spike_prob"],
            "spike_magnitude": wl["unseen_spike_magnitude"],
            "spike_duration": wl["unseen_spike_duration"],
        }
    if mode.startswith("heldout:"):
        name = mode.split(":", 1)[1]
        heldout = config["heldout"]
        if name not in heldout:
            raise ValueError(
                f"Unknown heldout config '{name}'. Known: {sorted(heldout)}"
            )
        return {key: heldout[name][key] for key in PATH_PARAMS}
    raise ValueError(f"Unsupported workload mode: {mode}")


class RandomizedWorkloadEnv(gym.Wrapper):
    """Workload env that redraws workload parameters at every reset.

    ``mode='randomized'`` draws from ``randomized_train`` with an RNG seeded
    by (training seed, episode index). ``mode='heldout:<name>'`` evaluates a
    fixed config from ``heldout``.
    """

    def __init__(self, config: dict[str, Any], seed: int, mode: str = "randomized") -> None:
        """Create the wrapper around a train-mode AutoscaleEnv."""
        base = AutoscaleEnv(config=config, mode="train")
        super().__init__(base)
        self.config = config
        self.mode = str(mode)
        self.base_seed = int(seed)
        self.episode_index = 0
        self.params: dict[str, Any] = {}
        if self.mode in RANDOMIZED_MODES:
            check_training_seed(self.base_seed, config)
        elif self.mode != "train" and not self.mode.startswith("heldout:"):
            raise ValueError(f"Unsupported workload mode: {self.mode}")
        elif self.mode not in RANDOMIZED_MODES:
            # Validate a fixed mode now, so a bad name fails at construction.
            resolve_workload_params(config, self.mode)

    def _apply(self, params: dict[str, Any], seed: int) -> None:
        """Write parameters into the inner workload generator."""
        workload = self.env.unwrapped.workload
        for name, value in params.items():
            setattr(workload, name, value)
        workload.reset(seed=seed)
        self.params = dict(params)

    def set_episode_index(self, index: int) -> None:
        """Fix the episode index so the next reset is reproducible."""
        self.episode_index = int(index)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Draw (or load) workload parameters for the new episode."""
        use_seed = self.base_seed if seed is None else int(seed)
        if self.mode in RANDOMIZED_MODES:
            check_training_seed(use_seed, self.config)
            seq = np.random.SeedSequence([use_seed, self.episode_index])
            params = sample_workload_params(self.config, np.random.default_rng(seq))
            inner_seed = int(seq.generate_state(1, dtype=np.uint32)[0])
        else:
            params = resolve_workload_params(self.config, self.mode)
            inner_seed = use_seed
        self._apply(params, inner_seed)
        obs, info = self.env.reset(seed=inner_seed, options=options)
        self.episode_index += 1
        return obs, info

    def reset_episode(self, seed: int, episode_index: int) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset for a named (seed, episode) pair, for reproducible runs."""
        self.base_seed = int(seed)
        self.episode_index = int(episode_index)
        return self.reset()


def make_randomized_env(
    config: dict[str, Any], seed: int, mode: str = "randomized"
) -> RandomizedWorkloadEnv:
    """Factory returning a reset RandomizedWorkloadEnv."""
    env = RandomizedWorkloadEnv(config=config, seed=seed, mode=mode)
    env.reset()
    return env
