"""Check the fixed no-time policy before a local shadow run."""

from pathlib import Path
import numpy as np
from stable_baselines3 import PPO

from backend.app.policies import NumpyPolicy
from scripts.export_artifacts import export_policy
from src.agents.obs_variants import make_obs_variant
from src.env.autoscale_env import AutoscaleEnv, load_config


def check_parity(directory: Path) -> int:
    """Compare deterministic actions over four simulator episodes."""
    stem = "ppo_seed0_rand_no_time"
    export_policy(stem, "ppo_rand_no_time", directory)
    policy = NumpyPolicy(directory / "ppo_rand_no_time.npz")
    model = PPO.load(Path("results/models") / (stem + ".zip"), device="cpu")
    env = make_obs_variant(AutoscaleEnv(config=load_config("configs/config.yaml")), "no_time")
    matches = 0
    rng = np.random.default_rng(42)
    for seed in range(42, 46):
        obs, _ = env.reset(seed=seed)
        for _ in range(500):
            action = policy.predict(obs)[0]
            matches += int(action == int(model.predict(obs, deterministic=True)[0]))
            obs = env.step(int(rng.integers(3)))[0]
    env.close()
    if matches != 2000:
        raise ValueError(f"Parity failed: {matches}/2000")
    return matches


if __name__ == "__main__":
    print(f"PPO no_time seed 0: {check_parity(Path('k8s/weights'))}/2000")
