"""Parity test: verify NumpyPolicy matches SB3 predict() 100% on 2000 obs."""

import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN, PPO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.env.autoscale_env import AutoscaleEnv, load_config  # noqa: E402
from app.policies import NumpyPolicy  # noqa: E402


def _collect_observations(n_obs: int = 2000, seed: int = 42) -> list[np.ndarray]:
    """Roll out AutoscaleEnv with random actions to collect observations."""
    cfg = load_config(str(ROOT / "backend" / "config" / "config.yaml"))
    env = AutoscaleEnv(cfg)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    observations: list[np.ndarray] = []
    for _ in range(n_obs):
        observations.append(obs.copy())
        action = int(rng.integers(0, env.action_space.n))
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()
    return observations


def test_numpy_parity() -> None:
    """Assert 100% action match between NumpyPolicy and SB3 for all exported models."""
    observations = _collect_observations(2000, seed=42)
    models_dir = ROOT / "backend" / "models"
    for algo in ("dqn", "ppo", "dqn_stable", "ppo_stable"):
        npz_path = models_dir / f"{algo}.npz"
        meta = json.loads((models_dir / f"{algo}.json").read_text(encoding="utf-8"))
        sb3_path = ROOT / "results" / "models" / f"{meta['seed_model']}.zip"

        np_policy = NumpyPolicy(npz_path)
        sb3_model = (
            PPO.load(sb3_path, device="cpu")
            if meta["type"] == "ppo"
            else DQN.load(sb3_path, device="cpu")
        )

        matches = 0
        for obs in observations:
            np_act, _ = np_policy.predict(obs, deterministic=True)
            sb3_act, _ = sb3_model.predict(obs, deterministic=True)
            if int(np_act) == int(sb3_act):
                matches += 1

        rate = 100.0 * matches / len(observations)
        print(f"{algo} ({meta['seed_model']}): {matches}/{len(observations)} ({rate:.2f}%)")
        assert matches == len(observations), f"{algo} parity {rate:.2f}% < 100%"


if __name__ == "__main__":
    test_numpy_parity()
