"""Gymnasium environment for cloud VM autoscaling."""

from collections import deque
from typing import Any
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import yaml

from .workload import WorkloadGenerator


def load_config(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _compute_train_workload_stats(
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
        """Initialize trace workload with optional scaling (mean, peak, percentile, none)."""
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
        """Return load at the given step index."""
        idx = min(step, len(self.trace) - 1)
        return float(self.trace[idx])


class AutoscaleEnv(gym.Env):
    """Cloud VM autoscaling environment with startup delay and SLA tracking."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str = "configs/config.yaml",
        mode: str = "train",
        load_trace: list[float] | np.ndarray | None = None,
        scale_mode: str = "none",
        warm_start: bool = False,
    ) -> None:
        """Initialize the autoscaling environment."""
        super().__init__()
        self.config: dict[str, Any] = (
            config if config is not None else load_config(config_path)
        )
        env_cfg = self.config["env"]
        rew_cfg = self.config["reward"]

        self.max_vms: int = int(env_cfg["max_vms"])
        self.min_vms: int = int(env_cfg["min_vms"])
        self.initial_vms: int = int(env_cfg["initial_vms"])
        self.startup_delay: int = int(env_cfg["startup_delay"])
        self.episode_len: int = int(env_cfg["episode_len"])
        self.vm_capacity: float = float(env_cfg["vm_capacity"])
        self.vm_cost_per_step: float = float(env_cfg["vm_cost_per_step"])
        self.sla_latency_threshold: float = float(env_cfg["sla_latency_threshold"])
        self.max_queue_len: float = float(env_cfg["max_queue_len"])
        self.base_latency_ms: float = float(env_cfg["base_latency_ms"])
        self.queue_latency_factor: float = float(env_cfg["queue_latency_factor"])
        self.trend_window: int = int(env_cfg["trend_window"])

        self.w_cost: float = float(rew_cfg["w_cost"])
        self.w_latency: float = float(rew_cfg["w_latency"])
        self.w_sla: float = float(rew_cfg["w_sla"])
        self.sla_penalty: float = float(rew_cfg["sla_penalty"])
        self.w_scale: float = float(rew_cfg.get("w_scale", 0.0))

        self.warm_start: bool = bool(warm_start)
        if load_trace is not None:
            wl_cfg = self.config["workload"]
            target_p95 = 0.7 * self.max_vms * self.vm_capacity
            train_mean: float | None = None
            train_p95: float | None = None
            if scale_mode in ("mean", "peak"):
                train_mean, train_p95 = _compute_train_workload_stats(self.config)
            self.workload: WorkloadGenerator | TraceWorkload = TraceWorkload(
                trace=load_trace,
                cycle_period=int(wl_cfg["cycle_period"]),
                base_rate=float(wl_cfg["base_rate"]),
                target_p95=target_p95,
                scale_mode=scale_mode,
                train_mean=train_mean,
                train_p95=train_p95,
            )
            self.episode_len = len(load_trace)
        else:
            self.workload = WorkloadGenerator(
                self.config, seed=int(self.config["seed"]), mode=mode
            )

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(5,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)

        self.active_vms: int = self.initial_vms
        self.pending_vms: list[int] = []
        self.queue_len: float = 0.0
        self.current_step: int = 0
        self.last_cpu_util: float = 0.0
        self.load_history: deque[float] = deque(maxlen=self.trend_window)

    def _get_obs(self) -> np.ndarray:
        """Compute normalized 5D observation vector in [0, 1]."""
        vm_norm = (self.active_vms - self.min_vms) / max(
            1, self.max_vms - self.min_vms
        )
        queue_norm = min(1.0, self.queue_len / max(1.0, self.max_queue_len))
        time_norm = (
            self.current_step % self.workload.cycle_period
        ) / max(1, self.workload.cycle_period)

        if len(self.load_history) >= 2:
            trend = self.load_history[-1] - float(np.mean(self.load_history))
            trend_norm = float(
                0.5 + 0.5 * np.tanh(trend / max(1.0, self.workload.base_rate))
            )
        else:
            trend_norm = 0.5

        obs = np.array(
            [
                np.clip(self.last_cpu_util, 0.0, 1.0),
                np.clip(queue_norm, 0.0, 1.0),
                np.clip(vm_norm, 0.0, 1.0),
                np.clip(time_norm, 0.0, 1.0),
                np.clip(trend_norm, 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        return obs

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset environment state deterministically given a seed."""
        super().reset(seed=seed)
        use_seed = int(self.config["seed"]) if seed is None else int(seed)
        self.workload.reset(seed=use_seed)

        if self.warm_start and isinstance(self.workload, TraceWorkload):
            # Warm-start rule: ceil(first_load / (0.7 * vm_capacity)) clamped to [min_vms, max_vms]
            first_load = self.workload.next_load(0)
            target_vms = int(np.ceil(first_load / max(1e-6, 0.7 * self.vm_capacity)))
            self.active_vms = int(np.clip(target_vms, self.min_vms, self.max_vms))
        else:
            self.active_vms = self.initial_vms
        self.pending_vms = []
        self.queue_len = 0.0
        self.current_step = 0
        self.last_cpu_util = 0.0
        self.load_history.clear()

        return self._get_obs(), {}

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance the environment by one step."""
        if action == 0 and self.active_vms > self.min_vms:
            self.active_vms -= 1
        elif action == 2 and (self.active_vms + len(self.pending_vms)) < self.max_vms:
            self.pending_vms.append(self.startup_delay)

        still_pending: list[int] = []
        for rem in self.pending_vms:
            if rem - 1 <= 0:
                self.active_vms = min(self.max_vms, self.active_vms + 1)
            else:
                still_pending.append(rem - 1)
        self.pending_vms = still_pending

        load = self.workload.next_load(self.current_step)
        self.load_history.append(load)

        total_demand = load + self.queue_len
        capacity = self.active_vms * self.vm_capacity
        served = min(total_demand, capacity)
        self.queue_len = min(self.max_queue_len, max(0.0, total_demand - served))

        self.last_cpu_util = min(1.0, total_demand / max(1e-6, capacity))
        latency = self.base_latency_ms + self.queue_latency_factor * self.queue_len
        cost = self.active_vms * self.vm_cost_per_step
        sla_violation = 1 if latency > self.sla_latency_threshold else 0

        reward_excl_scale = (
            -(self.w_cost * cost)
            - (self.w_latency * latency)
            - (self.w_sla * sla_violation * self.sla_penalty)
        )
        scale_penalty = self.w_scale if (self.w_scale > 0.0 and action != 1) else 0.0
        reward = reward_excl_scale - scale_penalty

        self.current_step += 1
        terminated = False
        truncated = self.current_step >= self.episode_len

        info: dict[str, Any] = {
            "cost": float(cost),
            "latency": float(latency),
            "sla_violation": int(sla_violation),
            "vm_count": int(self.active_vms),
            "load": float(load),
            "scale_penalty": float(scale_penalty),
            "reward_excl_scale": float(reward_excl_scale),
        }

        return self._get_obs(), float(reward), terminated, truncated, info
