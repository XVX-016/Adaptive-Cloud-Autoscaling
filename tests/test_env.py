"""Tests for AutoscaleEnv and WorkloadGenerator."""

import numpy as np
from gymnasium.utils.env_checker import check_env

from src.env.autoscale_env import AutoscaleEnv, load_config


def test_check_env() -> None:
    """Verify AutoscaleEnv passes gymnasium's check_env."""
    env = AutoscaleEnv()
    check_env(env, skip_render_check=True)
    print("check_env passed!")


def test_deterministic_reset() -> None:
    """Confirm two resets with the same seed produce identical trajectories."""
    env = AutoscaleEnv()
    seed = 123
    actions = [2, 1, 0, 2, 2, 1, 0, 1, 2, 1]

    obs1, _ = env.reset(seed=seed)
    traj1 = [obs1.copy()]
    for a in actions:
        obs, rew, _, _, info = env.step(a)
        traj1.append((obs.copy(), rew, info["load"]))

    obs2, _ = env.reset(seed=seed)
    traj2 = [obs2.copy()]
    for a in actions:
        obs, rew, _, _, info = env.step(a)
        traj2.append((obs.copy(), rew, info["load"]))

    assert np.allclose(traj1[0], traj2[0]), "Initial observations differ!"
    for step_idx in range(1, len(traj1)):
        o1, r1, l1 = traj1[step_idx]
        o2, r2, l2 = traj2[step_idx]
        assert np.allclose(o1, o2), f"Obs differ at step {step_idx}"
        assert r1 == r2, f"Reward differs at step {step_idx}"
        assert l1 == l2, f"Load differs at step {step_idx}"
    print("Deterministic reset test passed!")


def test_random_episode() -> None:
    """Run one random-policy episode and print summary metrics."""
    cfg = load_config()
    env = AutoscaleEnv(config=cfg)
    obs, _ = env.reset(seed=int(cfg["seed"]))
    rng = np.random.default_rng(int(cfg["seed"]))

    total_reward = 0.0
    costs: list[float] = []
    latencies: list[float] = []
    sla_violations: list[int] = []

    done = False
    while not done:
        action = int(rng.integers(0, 3))
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        costs.append(info["cost"])
        latencies.append(info["latency"])
        sla_violations.append(info["sla_violation"])
        done = terminated or truncated

    avg_cost = float(np.mean(costs))
    avg_latency = float(np.mean(latencies))
    sla_pct = 100.0 * float(np.mean(sla_violations))
    print(
        f"Random episode -> Total Reward: {total_reward:.2f}, "
        f"Avg Cost: {avg_cost:.2f}, Avg Latency: {avg_latency:.2f} ms, "
        f"SLA Violation: {sla_pct:.2f}%"
    )


if __name__ == "__main__":
    test_check_env()
    test_deterministic_reset()
    test_random_episode()
