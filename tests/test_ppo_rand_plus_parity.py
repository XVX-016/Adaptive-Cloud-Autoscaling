"""Parity test: verify PlusNumpyPolicy matches SB3 ppo_seed0_rand_plus 100% on 2000 obs."""

import sys
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.env.autoscale_env import AutoscaleEnv as BackendEnv, load_config  # noqa: E402
from app.policies import PlusNumpyPolicy  # noqa: E402
from src.agents.obs_variants import ObsVariantWrapper  # noqa: E402


@pytest.mark.parametrize("backend_input", [False, True])
def test_ppo_rand_plus_parity(backend_input: bool) -> None:
    """Assert 2000/2000 action match between PlusNumpyPolicy and SB3 ppo_seed0_rand_plus."""
    cfg = load_config(str(ROOT / "backend" / "config" / "config.yaml"))
    base_env = BackendEnv(cfg)
    wrapped = ObsVariantWrapper(base_env, variant="plus")

    np_policy = PlusNumpyPolicy(ROOT / "backend" / "models" / "ppo_rand_plus_seed0.npz")
    sb3_model = PPO.load(
        ROOT / "results" / "models" / "ppo_seed0_rand_plus.zip", device="cpu"
    )

    obs_9d, _ = wrapped.reset(seed=42)
    np_policy.reset()

    rng = np.random.default_rng(42)
    matches = 0
    n_obs = 2000
    for step in range(n_obs):
        sb3_act, _ = sb3_model.predict(obs_9d, deterministic=True)
        np_act, _ = np_policy.predict(obs_9d[:5] if backend_input else obs_9d, deterministic=True, env=base_env)
        if int(np_act) == int(sb3_act):
            matches += 1

        action = int(sb3_act) if backend_input else int(rng.integers(0, 3))
        obs_9d, _, terminated, truncated, _ = wrapped.step(action)
        if terminated or truncated:
            obs_9d, _ = wrapped.reset(seed=42 + step // 500 + 1)
            np_policy.reset()

    rate = 100.0 * matches / n_obs
    print(f"ppo_rand_plus (ppo_seed0_rand_plus): {matches}/{n_obs} ({rate:.2f}%)")
    assert matches == n_obs, f"ppo_rand_plus parity {rate:.2f}% < 100%"


if __name__ == "__main__":
    test_ppo_rand_plus_parity(False)
    test_ppo_rand_plus_parity(True)
