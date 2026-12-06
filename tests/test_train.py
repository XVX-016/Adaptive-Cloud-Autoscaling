"""Smoke test for DQN and PPO training, save/load, and evaluation."""

import time
from pathlib import Path
from typing import Any

import pandas as pd
from stable_baselines3 import DQN, PPO

from src.agents.common import make_env
from src.agents.train_dqn import train_dqn
from src.agents.train_ppo import train_ppo
from src.baselines.load_tuned import load_tuned_baseline
from src.env.autoscale_env import load_config
from src.eval.rollout import evaluate_policy


def _mean_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Extract the mean row metrics from evaluate_policy output."""
    row = df[df["seed"] == "mean"].iloc[0]
    return {
        "total_reward": float(row["total_reward"]),
        "avg_cost": float(row["avg_cost"]),
        "avg_latency": float(row["avg_latency"]),
        "sla_violation_pct": float(row["sla_violation_pct"]),
    }


def test_smoke_train() -> None:
    """Run 5000-step smoke training for DQN and PPO, verify save/load, and compare."""
    config: dict[str, Any] = load_config("configs/config.yaml")
    eval_seeds = [int(s) for s in config["train"]["eval_seeds"]]
    smoke_steps = 5000

    t0 = time.perf_counter()
    dqn_path = train_dqn(seed=0, timesteps=smoke_steps, safety=True, mode="train")
    dqn_elapsed = time.perf_counter() - t0
    dqn_sps = smoke_steps / dqn_elapsed

    t1 = time.perf_counter()
    ppo_path = train_ppo(seed=0, timesteps=smoke_steps, safety=True, mode="train")
    ppo_elapsed = time.perf_counter() - t1
    ppo_sps = smoke_steps / ppo_elapsed

    assert Path(dqn_path).exists(), f"Missing DQN model at {dqn_path}"
    assert Path(ppo_path).exists(), f"Missing PPO model at {ppo_path}"

    dqn_model = DQN.load(str(dqn_path))
    ppo_model = PPO.load(str(ppo_path))

    baseline = load_tuned_baseline(config)

    def env_factory(mode: str) -> Any:
        return make_env(config, seed=eval_seeds[0], mode=mode, safety=True)

    rows: list[dict[str, Any]] = []
    for name, policy in [
        ("Tuned Threshold", baseline),
        ("DQN-smoke", dqn_model),
        ("PPO-smoke", ppo_model),
    ]:
        df = evaluate_policy(env_factory, policy, seeds=eval_seeds, mode="train")
        metrics = _mean_metrics(df)
        rows.append({"policy": name, **metrics})

    summary = pd.DataFrame(rows)
    print("\n=== Smoke Evaluation (5000 steps) ===")
    print(summary.to_string(index=False))
    print(
        f"\nThroughput: DQN = {dqn_sps:.1f} steps/s ({dqn_elapsed:.2f}s), "
        f"PPO = {ppo_sps:.1f} steps/s ({ppo_elapsed:.2f}s)"
    )


if __name__ == "__main__":
    test_smoke_train()
