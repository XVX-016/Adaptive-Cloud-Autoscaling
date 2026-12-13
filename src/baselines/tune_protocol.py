"""Candidate pool, scoring, and selection for the two-stage tuning protocol."""

from typing import Any

import numpy as np

from src.agents.randomized_env import RandomizedWorkloadEnv
from src.baselines.registry import build_baseline
from src.env.autoscale_env import AutoscaleEnv
from src.eval.rollout import evaluate_policy

_WORKER_CONFIG: dict[str, Any] | None = None
_WORKER_PROFILE: dict[str, Any] | None = None


def worker_init(config: dict[str, Any], profile: dict[str, Any]) -> None:
    """Store config and profile once per worker process."""
    global _WORKER_CONFIG, _WORKER_PROFILE
    _WORKER_CONFIG = config
    _WORKER_PROFILE = profile


def search_ranges(config: dict[str, Any], name: str) -> dict[str, list[Any]]:
    """Return the configured search ranges for one baseline."""
    ranges = config.get("baselines", {}).get(name, {}).get("search_ranges", {})
    if not ranges:
        raise ValueError(f"No search_ranges configured for baseline '{name}'")
    return {key: list(values) for key, values in ranges.items()}


def grid_candidates(ranges: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Return the full grid of threshold parameter sets."""
    out: list[dict[str, Any]] = []
    for up in ranges["up_thr"]:
        for down in ranges["down_thr"]:
            if float(down) >= float(up):
                continue
            for cooldown in ranges["cooldown"]:
                out.append(
                    {
                        "up_thr": float(up),
                        "down_thr": float(down),
                        "cooldown": int(cooldown),
                    }
                )
    return out


def build_pool(
    config: dict[str, Any],
    name: str,
    n_configs: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Build the stage-1 candidate pool: random search, plus the grid for threshold."""
    ranges = search_ranges(config, name)
    keys = list(ranges)
    pool: dict[tuple[Any, ...], dict[str, Any]] = {}

    if name == "threshold":
        for params in grid_candidates(ranges):
            pool[tuple(sorted(params.items()))] = params

    evaluated = 0
    while evaluated < n_configs:
        params = {k: ranges[k][int(rng.integers(0, len(ranges[k])))] for k in keys}
        if name == "threshold" and float(params["down_thr"]) >= float(params["up_thr"]):
            continue
        evaluated += 1
        pool.setdefault(tuple(sorted(params.items())), params)
    return list(pool.values())


def make_env(config: dict[str, Any], mode: str, seed: int) -> Any:
    """Build the env for a tuning workload.

    'randomized' draws workload parameters per episode; 'heldout:<name>'
    uses one fixed config; 'train'/'unseen' use the fixed workloads.
    """
    if mode == "randomized" or mode.startswith("heldout:"):
        return RandomizedWorkloadEnv(config=config, seed=seed, mode=mode)
    return AutoscaleEnv(config=config, mode=mode)


def evaluate_stats(
    config: dict[str, Any],
    name: str,
    params: dict[str, Any],
    mode: str,
    seeds: list[int],
    profile: dict[str, Any] | None,
) -> dict[str, float]:
    """Return mean and std metrics for one candidate on the given seeds."""
    policy = build_baseline(name, params=params, config=config, profile=profile)
    env_factory = lambda m: make_env(config, mode, seeds[0])
    df = evaluate_policy(env_factory, policy, seeds, mode=mode)
    mean_row = df[df["seed"] == "mean"].iloc[0]
    std_row = df[df["seed"] == "std"].iloc[0]
    return {
        "reward_mean": float(mean_row["total_reward"]),
        "reward_std": float(std_row["total_reward"]),
        "reward_excl_scale_mean": float(mean_row["reward_excl_scale"]),
        "reward_excl_scale_std": float(std_row["reward_excl_scale"]),
        "sla_mean": float(mean_row["sla_violation_pct"]),
        "sla_std": float(std_row["sla_violation_pct"]),
        "cost_mean": float(mean_row["avg_cost"]),
        "latency_mean": float(mean_row["avg_latency"]),
        "n_seeds": len(seeds),
    }


def score_task(task: tuple[str, dict[str, Any], str, list[int]]) -> dict[str, Any]:
    """Worker entry point: score one candidate with the inherited config."""
    name, params, mode, seeds = task
    assert _WORKER_CONFIG is not None and _WORKER_PROFILE is not None
    stats = evaluate_stats(
        _WORKER_CONFIG, name, params, mode, seeds, _WORKER_PROFILE
    )
    return {"params": params, **stats}


def rank_key(stats: dict[str, Any]) -> tuple[float, float, float]:
    """Sort key that puts the best candidate first (SLA < 5% then reward)."""
    feasible = stats["sla_mean"] < 5.0
    if feasible:
        return (0.0, -stats["reward_mean"], stats["sla_mean"])
    return (1.0, stats["sla_mean"], -stats["reward_mean"])


def select_best(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the candidate with the best rank key."""
    assert candidates, "select_best needs at least one candidate"
    return min(candidates, key=rank_key)


def edge_params(
    params: dict[str, Any], ranges: dict[str, list[Any]]
) -> list[str]:
    """Return parameter names whose chosen value sits on a range edge."""
    edges: list[str] = []
    for key, values in ranges.items():
        chosen = params[key]
        if chosen == min(values) or chosen == max(values):
            edges.append(key)
    return edges
