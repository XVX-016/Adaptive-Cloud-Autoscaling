"""Random-search tuning for every baseline in the registry."""

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.baselines.registry import DEFAULTS, build_baseline
from src.env.autoscale_env import AutoscaleEnv, load_config
from src.eval.rollout import evaluate_policy

NAMES = [
    "threshold",
    "hpa_style",
    "target_tracking",
    "step_scaling",
    "scheduled",
    "predictive",
    "static",
]
MODES = ("train", "unseen")
REWARDS = ("default", "stable")
OUT_DIR = Path("results/logs/baselines_tuned")


def _env_config(config: dict[str, Any], reward: str) -> dict[str, Any]:
    """Return a config copy with the reward weights for this setting."""
    cfg = copy.deepcopy(config)
    if reward == "stable":
        cfg["reward"]["w_scale"] = float(cfg["stable"]["w_scale"])
    return cfg


def _ranges(config: dict[str, Any], name: str) -> dict[str, list[Any]]:
    """Return the configured search ranges for one baseline."""
    base = config.get("baselines", {})
    ranges = base.get(name, {}).get("search_ranges", {})
    if not ranges:
        raise ValueError(f"No search_ranges configured for baseline '{name}'")
    return {k: list(v) for k, v in ranges.items()}


def _evaluate(
    config: dict[str, Any],
    name: str,
    params: dict[str, Any],
    mode: str,
    seeds: list[int],
    profile: dict[str, Any] | None,
) -> tuple[float, float]:
    """Return mean total reward and mean SLA violation on tuning seeds."""
    policy = build_baseline(name, params=params, config=config, profile=profile)
    env_factory = lambda m: AutoscaleEnv(config=config, mode=m)
    df = evaluate_policy(env_factory, policy, seeds, mode=mode)
    mean_row = df[df["seed"] == "mean"].iloc[0]
    return float(mean_row["total_reward"]), float(mean_row["sla_violation_pct"])


def _better(
    candidate: tuple[float, float], best: tuple[float, float] | None
) -> bool:
    """Apply the selection rule: best reward with SLA < 5%, else lowest SLA."""
    if best is None:
        return True
    cand_reward, cand_sla = candidate
    best_reward, best_sla = best
    cand_ok = cand_sla < 5.0
    best_ok = best_sla < 5.0
    if cand_ok != best_ok:
        return cand_ok
    if cand_ok:
        return cand_reward > best_reward
    if cand_sla != best_sla:
        return cand_sla < best_sla
    return cand_reward > best_reward


def _edge_params(
    params: dict[str, Any], ranges: dict[str, list[Any]]
) -> list[str]:
    """Return parameter names whose chosen value sits on a range edge."""
    edges: list[str] = []
    for key, values in ranges.items():
        chosen = params[key]
        if chosen == min(values) or chosen == max(values):
            edges.append(key)
    return edges


def tune_baseline(
    name: str,
    mode: str,
    reward: str,
    config: dict[str, Any],
    profile: dict[str, Any] | None,
    seeds: list[int],
    n_configs: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Random-search one baseline for one workload and reward setting."""
    ranges = _ranges(config, name)
    keys = list(ranges)
    best_params: dict[str, Any] | None = None
    best_score: tuple[float, float] | None = None

    evaluated = 0
    while evaluated < n_configs:
        params = {k: ranges[k][int(rng.integers(0, len(ranges[k])))] for k in keys}
        if name == "threshold" and params["down_thr"] >= params["up_thr"]:
            # An inverted pair (scale down above the scale-up threshold) is not
            # a valid threshold autoscaler, so it is not a candidate.
            continue
        evaluated += 1
        score = _evaluate(config, name, params, mode, seeds, profile)
        if _better(score, best_score):
            best_score = score
            best_params = params

    assert best_params is not None and best_score is not None
    edges = _edge_params(best_params, ranges)
    return {
        "name": name,
        "mode": mode,
        "reward": reward,
        "params": best_params,
        "mean_reward": best_score[0],
        "mean_sla_violation_pct": best_score[1],
        "search_ranges": ranges,
        "on_range_edge": bool(edges),
        "edge_params": edges,
        "n_configs": n_configs,
        "tuning_seeds": seeds,
    }


def main() -> None:
    """Tune every baseline in all four settings and save JSON results."""
    config = load_config("configs/config.yaml")
    tune_cfg = config["baselines"]["tune"]
    n_configs = int(tune_cfg["n_configs"])
    rng = np.random.default_rng(int(tune_cfg["seed"]))
    seeds = [int(s) for s in config["train"]["train_seeds"]]

    from src.baselines.profile import load_profile

    train_profile = load_profile(config, mode="train")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("name | mode | reward | params | edge")
    for name in NAMES:
        for mode in MODES:
            for reward in REWARDS:
                cfg = _env_config(config, reward)
                result = tune_baseline(
                    name, mode, reward, cfg, train_profile, seeds, n_configs, rng
                )
                out = OUT_DIR / f"{name}_{mode}_{reward}.json"
                out.write_text(json.dumps(result, indent=2), encoding="utf-8")
                edge = ",".join(result["edge_params"]) or "-"
                print(
                    f"{name} | {mode} | {reward} | {result['params']} | "
                    f"{edge} | reward={result['mean_reward']:.2f} "
                    f"sla={result['mean_sla_violation_pct']:.2f}"
                )


if __name__ == "__main__":
    main()
