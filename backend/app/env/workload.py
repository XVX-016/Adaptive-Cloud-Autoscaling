"""Workload generator for cloud autoscaling simulation."""

from typing import Any
import numpy as np


class WorkloadGenerator:
    """Generates non-stationary request workloads with cycles and spikes."""

    def __init__(
        self,
        config: dict[str, Any],
        seed: int | None = None,
        mode: str = "train",
    ) -> None:
        """Initialize the workload generator from configuration."""
        if mode not in ("train", "unseen"):
            raise ValueError(f"Unsupported workload mode: {mode}")
        self.mode = mode
        wl = config["workload"]
        self.base_rate: float = float(wl["base_rate"])

        if mode == "train":
            self.cycle_amplitude: float = float(wl["cycle_amplitude"])
            self.cycle_period: int = int(wl["cycle_period"])
            self.spike_prob: float = float(wl["spike_prob"])
            self.spike_magnitude: float = float(wl["spike_magnitude"])
            self.spike_duration: int = int(wl["spike_duration"])
        else:
            self.cycle_amplitude = float(wl["unseen_cycle_amplitude"])
            self.cycle_period = int(wl["unseen_cycle_period"])
            self.spike_prob = float(wl["unseen_spike_prob"])
            self.spike_magnitude = float(wl["unseen_spike_magnitude"])
            self.spike_duration = int(wl["unseen_spike_duration"])

        self.default_seed: int = int(config["seed"]) if seed is None else int(seed)
        self.rng: np.random.Generator = np.random.default_rng(self.default_seed)
        self._spike_remaining: int = 0

    def reset(self, seed: int | None = None) -> None:
        """Reset the random number generator and spike state."""
        use_seed = self.default_seed if seed is None else int(seed)
        self.rng = np.random.default_rng(use_seed)
        self._spike_remaining = 0

    def next_load(self, t: int) -> float:
        """Return the request load at step t."""
        cycle = self.cycle_amplitude * np.sin(2.0 * np.pi * t / self.cycle_period)
        expected_rate = max(1.0, self.base_rate + cycle)
        base_load = float(self.rng.poisson(expected_rate))

        if self._spike_remaining > 0:
            self._spike_remaining -= 1
            spike = self.spike_magnitude
        elif float(self.rng.random()) < self.spike_prob:
            self._spike_remaining = max(0, self.spike_duration - 1)
            spike = self.spike_magnitude
        else:
            spike = 0.0

        return max(0.0, base_load + spike)
