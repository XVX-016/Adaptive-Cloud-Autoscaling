"""Shared episode rollout and policy evaluation utilities."""

from typing import Any, Callable
import numpy as np
import pandas as pd

from src.baselines.static import StaticPolicy


def run_episode(env: Any, policy: Any, seed: int) -> dict[str, Any]:
    """Run a single episode and return summary metrics plus per-step arrays."""
    if hasattr(policy, "reset"):
        policy.reset()

    obs, _ = env.reset(seed=seed)
    if isinstance(policy, StaticPolicy) and hasattr(env, "active_vms"):
        # Static oracle: a fixed-size policy must have its VMs from step 0.
        # The env has no per-run initial-VM option, so set the count directly
        # after reset() for StaticPolicy runs only. Pending VMs are already
        # empty after reset().
        env.active_vms = policy.n_vms
    done = False

    rewards: list[float] = []
    rewards_excl_scale: list[float] = []
    costs: list[float] = []
    latencies: list[float] = []
    vm_counts: list[int] = []
    loads: list[float] = []
    sla_violations: list[int] = []
    scaling_actions = 0
    scale_flips = 0
    prev_dir: int | None = None

    while not done:
        action, _ = policy.predict(obs, deterministic=True)
        act_int = int(action)
        obs, reward, terminated, truncated, info = env.step(act_int)
        done = bool(terminated or truncated)

        if act_int != 1:
            scaling_actions += 1
            if prev_dir is not None and act_int != prev_dir:
                scale_flips += 1
            prev_dir = act_int

        rewards.append(float(reward))
        rewards_excl_scale.append(float(info.get("reward_excl_scale", reward)))
        costs.append(float(info["cost"]))
        latencies.append(float(info["latency"]))
        vm_counts.append(int(info["vm_count"]))
        loads.append(float(info["load"]))
        sla_violations.append(int(info["sla_violation"]))

    return {
        "total_reward": float(np.sum(rewards)),
        "reward_excl_scale": float(np.sum(rewards_excl_scale)),
        "avg_cost": float(np.mean(costs)),
        "avg_latency": float(np.mean(latencies)),
        "sla_violation_pct": float(100.0 * np.mean(sla_violations)),
        "avg_vm_count": float(np.mean(vm_counts)),
        "scaling_actions": float(scaling_actions),
        "scale_flips": float(scale_flips),
        "reward": np.array(rewards, dtype=np.float32),
        "cost": np.array(costs, dtype=np.float32),
        "latency": np.array(latencies, dtype=np.float32),
        "vm_count": np.array(vm_counts, dtype=np.int32),
        "load": np.array(loads, dtype=np.float32),
        "sla_violation": np.array(sla_violations, dtype=np.int32),
    }


def evaluate_policy(
    env_factory: Callable[[str], Any],
    policy: Any,
    seeds: list[int],
    mode: str = "train",
) -> pd.DataFrame:
    """Evaluate a policy across multiple seeds and append mean and std rows."""
    rows: list[dict[str, Any]] = []
    env = env_factory(mode)
    for seed in seeds:
        ep = run_episode(env, policy, seed)
        rows.append(
            {
                "seed": seed,
                "total_reward": ep["total_reward"],
                "reward_excl_scale": ep["reward_excl_scale"],
                "avg_cost": ep["avg_cost"],
                "avg_latency": ep["avg_latency"],
                "sla_violation_pct": ep["sla_violation_pct"],
                "avg_vm_count": ep["avg_vm_count"],
                "scaling_actions": ep["scaling_actions"],
                "scale_flips": ep["scale_flips"],
            }
        )

    df = pd.DataFrame(rows)
    metric_cols = [
        "total_reward",
        "reward_excl_scale",
        "avg_cost",
        "avg_latency",
        "sla_violation_pct",
        "avg_vm_count",
        "scaling_actions",
        "scale_flips",
    ]
    mean_row: dict[str, Any] = {"seed": "mean", **df[metric_cols].mean().to_dict()}
    std_row: dict[str, Any] = {
        "seed": "std",
        **df[metric_cols].std(ddof=0).to_dict(),
    }
    return pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
