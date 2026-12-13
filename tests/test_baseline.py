"""Tests for threshold baseline, rollout utility, and policy comparison."""

import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from src.baselines.threshold_autoscaler import ThresholdAutoscaler
from src.env.autoscale_env import AutoscaleEnv, load_config
from src.eval.rollout import evaluate_policy


class RandomPolicy:
    """Uniform random policy with SB3-compatible predict interface."""

    def __init__(self, n_actions: int = 3, seed: int = 0) -> None:
        """Initialize RNG for reproducible random actions."""
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        """No-op reset for interface compatibility."""

    def predict(
        self, obs: np.ndarray, deterministic: bool = True
    ) -> tuple[int, None]:
        """Sample a random discrete action."""
        _ = obs, deterministic
        return int(self.rng.integers(0, self.n_actions)), None


def test_threshold_cooldown_and_predict() -> None:
    """Verify ThresholdAutoscaler enforces cooldown and SB3 predict() shape."""
    policy = ThresholdAutoscaler(up_thr=0.75, down_thr=0.30, cooldown=2)
    high_obs = np.array([0.9, 0.0, 0.1, 0.0, 0.5], dtype=np.float32)

    a1, s1 = policy.predict(high_obs, deterministic=True)
    a2, _ = policy.predict(high_obs, deterministic=True)
    a3, _ = policy.predict(high_obs, deterministic=True)
    a4, _ = policy.predict(high_obs, deterministic=True)

    assert (a1, s1) == (2, None)
    assert a2 == 1
    assert a3 == 1
    assert a4 == 2

    policy.reset()
    low_obs = np.array([0.1, 0.0, 0.1, 0.0, 0.5], dtype=np.float32)
    assert policy.act(low_obs) == 0


def test_baseline_comparison() -> None:
    """Compare random, default threshold, and tuned threshold over 5 seeds."""
    config: dict[str, Any] = load_config("configs/config.yaml")
    base_cfg = config["baseline"]
    seeds = [0, 1, 2, 3, 4]

    def env_factory(mode: str) -> AutoscaleEnv:
        return AutoscaleEnv(config=config, mode=mode)

    random_policy = RandomPolicy(seed=int(config["seed"]))
    default_policy = ThresholdAutoscaler(
        up_thr=float(base_cfg["scale_up_threshold"]),
        down_thr=float(base_cfg["scale_down_threshold"]),
        cooldown=int(base_cfg["cooldown_steps"]),
    )

    best_path = Path("results/logs/best_baseline.json")
    assert best_path.exists(), "Run python -m src.baselines.tune_all first."
    with open(best_path, "r", encoding="utf-8") as f:
        best_cfg = json.load(f)

    tuned_policy = ThresholdAutoscaler(
        up_thr=float(best_cfg["scale_up_threshold"]),
        down_thr=float(best_cfg["scale_down_threshold"]),
        cooldown=int(best_cfg["cooldown_steps"]),
    )

    policies = {
        "Random": random_policy,
        "Default Threshold": default_policy,
        "Tuned Threshold": tuned_policy,
    }

    summary_rows: list[dict[str, Any]] = []
    for name, pol in policies.items():
        df = evaluate_policy(env_factory, pol, seeds, mode="train")
        assert len(df) == len(seeds) + 2
        mean_r = df[df["seed"] == "mean"].iloc[0]
        std_r = df[df["seed"] == "std"].iloc[0]
        summary_rows.append(
            {
                "Policy": name,
                "Reward": f"{mean_r['total_reward']:.2f} +/- {std_r['total_reward']:.2f}",
                "Cost": f"{mean_r['avg_cost']:.2f} +/- {std_r['avg_cost']:.2f}",
                "Latency": f"{mean_r['avg_latency']:.2f} +/- {std_r['avg_latency']:.2f}",
                "SLA %": f"{mean_r['sla_violation_pct']:.2f} +/- {std_r['sla_violation_pct']:.2f}",
            }
        )

    table = pd.DataFrame(summary_rows)
    print("\n" + table.to_string(index=False))


if __name__ == "__main__":
    test_threshold_cooldown_and_predict()
    test_baseline_comparison()
    print("\nAll baseline tests passed.")
