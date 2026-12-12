"""Trace-driven replay environment for the backend."""

from typing import Any

import numpy as np

from .autoscale_env import AutoscaleEnv
from .workload import WorkloadGenerator


def compute_train_workload_stats(
    config: dict[str, Any], num_seeds: int = 100
) -> tuple[float, float]:
    """Compute mean and 95th-percentile load of the training workload."""
    wl = WorkloadGenerator(config, mode="train")
    ep_len = int(config["env"]["episode_len"])
    loads: list[float] = []
    for seed in range(num_seeds):
        wl.reset(seed=seed)
        for t in range(ep_len):
            loads.append(wl.next_load(t))
    arr = np.asarray(loads, dtype=np.float64)
    return float(np.mean(arr)), float(np.percentile(arr, 95))


class TraceWorkload:
    """Trace-driven workload source for replay mode."""

    def __init__(
        self,
        trace: list[float] | np.ndarray,
        cycle_period: int,
        base_rate: float,
        target_p95: float,
        scale_mode: str = "none",
        train_mean: float | None = None,
        train_p95: float | None = None,
    ) -> None:
        """Initialize the trace and apply the scale mapping (mean/peak/percentile/none)."""
        self.cycle_period = int(cycle_period)
        self.base_rate = float(base_rate)
        arr = np.maximum(0.0, np.asarray(trace, dtype=np.float64))
        if len(arr) > 0:
            if scale_mode == "mean" and train_mean is not None:
                cur_mean = float(np.mean(arr))
                if cur_mean > 1e-9:
                    arr = arr * (train_mean / cur_mean)
            elif scale_mode == "peak" and train_p95 is not None:
                p99 = float(np.percentile(arr, 99))
                if p99 > 1e-9:
                    arr = arr * (train_p95 / p99)
            elif scale_mode == "percentile":
                p95 = float(np.percentile(arr, 95))
                if p95 > 1e-9:
                    arr = arr * (target_p95 / p95)
        self.trace = arr

    def reset(self, seed: int | None = None) -> None:
        """No-op reset for deterministic trace replay."""
        _ = seed

    def next_load(self, step: int) -> float:
        """Return the load at the given step index."""
        return float(self.trace[min(step, len(self.trace) - 1)])


class ReplayAutoscaleEnv(AutoscaleEnv):
    """AutoscaleEnv whose load comes from a user trace, with an optional warm start."""

    def __init__(
        self,
        config: dict[str, Any],
        load_trace: list[float] | np.ndarray,
        scale_mode: str = "none",
        warm_start: bool = False,
    ) -> None:
        """Build a trace-driven environment on top of the standard dynamics."""
        super().__init__(config=config, mode="train")
        wl_cfg = self.config["workload"]
        train_mean: float | None = None
        train_p95: float | None = None
        if scale_mode in ("mean", "peak"):
            train_mean, train_p95 = compute_train_workload_stats(self.config)
        self.workload = TraceWorkload(
            trace=load_trace,
            cycle_period=int(wl_cfg["cycle_period"]),
            base_rate=float(wl_cfg["base_rate"]),
            target_p95=0.7 * self.max_vms * self.vm_capacity,
            scale_mode=scale_mode,
            train_mean=train_mean,
            train_p95=train_p95,
        )
        self.episode_len = len(load_trace)
        self.warm_start = bool(warm_start)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset, then apply the warm-start VM count from the first trace step."""
        obs, info = super().reset(seed=seed, options=options)
        if self.warm_start and isinstance(self.workload, TraceWorkload):
            first_load = self.workload.next_load(0)
            target = int(np.ceil(first_load / max(1e-6, 0.7 * self.vm_capacity)))
            self.active_vms = int(np.clip(target, self.min_vms, self.max_vms))
            obs = self._get_obs()
        return obs, info
