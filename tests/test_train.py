"""Smoke test for DQN and PPO training, save/load, and evaluation."""

import hashlib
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


def _sha256_map(models_dir: Path) -> dict[str, str]:
    """Return a name -> SHA-256 map for every model file in a folder."""
    hashes: dict[str, str] = {}
    for path in sorted(models_dir.glob("*.zip")):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def test_smoke_train(tmp_path: Path) -> None:
    """Run 5000-step smoke training for DQN and PPO and compare with the baseline."""
    config: dict[str, Any] = load_config("configs/config.yaml")
    eval_seeds = [int(s) for s in config["train"]["eval_seeds"]]
    smoke_steps = 5000
    # Smoke models must never land in results/models: write into pytest's tmp_path.
    smoke_dir = tmp_path / "smoke"
    models_before = _sha256_map(Path("results/models"))

    t0 = time.perf_counter()
    dqn_path = train_dqn(
        seed=0, timesteps=smoke_steps, safety=True, mode="train", out_dir=smoke_dir
    )
    dqn_elapsed = time.perf_counter() - t0
    dqn_sps = smoke_steps / dqn_elapsed

    t1 = time.perf_counter()
    ppo_path = train_ppo(
        seed=0, timesteps=smoke_steps, safety=True, mode="train", out_dir=smoke_dir
    )
    ppo_elapsed = time.perf_counter() - t1
    ppo_sps = smoke_steps / ppo_elapsed

    models_after = _sha256_map(Path("results/models"))
    assert models_after == models_before, (
        "Smoke training changed results/models: "
        f"{sorted(set(models_after) ^ set(models_before))} "
        f"{sorted(k for k in models_before if models_after.get(k) != models_before[k])}"
    )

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
