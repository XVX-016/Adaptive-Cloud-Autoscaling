"""Reproduce the pre-Task-32 tuned params for Scheduled and Predictive (train)."""

import numpy as np

from src.baselines.registry import build_baseline
from src.env.autoscale_env import AutoscaleEnv, load_config
from src.eval.rollout import evaluate_policy

TUNE_SEEDS = [0, 1, 2, 3, 4]
EVAL_SEEDS = [100, 101, 102, 103, 104]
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


def draws_for_setting(config, name, rng):
    """Draw the 300 old-protocol candidates for one setting."""
    ranges = config["baselines"][name]["search_ranges"]
    keys = list(ranges)
    out = []
    evaluated = 0
    while evaluated < 300:
        params = {k: ranges[k][int(rng.integers(0, len(ranges[k])))] for k in keys}
        if name == "threshold" and params["down_thr"] >= params["up_thr"]:
            continue
        evaluated += 1
        out.append(params)
    return out


def best_old(config, name, candidates):
    env_factory = lambda m: AutoscaleEnv(config=config, mode=m)
    best = None
    for params in candidates:
        policy = build_baseline(name, params=params, config=config, profile=None)
        df = evaluate_policy(env_factory, policy, TUNE_SEEDS, mode="train")
        mean = df[df["seed"] == "mean"].iloc[0]
        reward = float(mean["total_reward"])
        sla = float(mean["sla_violation_pct"])
        if sla >= 5.0:
            continue
        if best is None or reward > best[1]:
            best = (params, reward, sla)
    return best


def main():
    """Replay the old RNG stream and report the recovered parameters."""
    config = load_config("configs/config.yaml")
    from src.baselines.profile import load_profile

    profile = load_profile(config, mode="train")
    rng = np.random.default_rng(int(config["baselines"]["tune"]["seed"]))
    targets = {("scheduled", "train", "default"), ("predictive", "train", "default")}
    recovered = {}
    for name in NAMES:
        for mode in MODES:
            for reward in REWARDS:
                candidates = draws_for_setting(config, name, rng)
                if (name, mode, reward) in targets:
                    best = best_old(config, name, candidates)
                    recovered[name] = best
                    print(f"{name} old params: {best[0]} tune reward {best[1]:.2f} SLA {best[2]:.2f}")
    print("\nCheck against old Task-27 unseen rows (seeds 100-104):")
    for name, (params, _r, _s) in recovered.items():
        policy = build_baseline(name, params=params, config=config, profile=profile)
        env_factory = lambda m: AutoscaleEnv(config=config, mode=m)
        df = evaluate_policy(env_factory, policy, EVAL_SEEDS, mode="unseen")
        mean = df[df["seed"] == "mean"].iloc[0]
        std = df[df["seed"] == "std"].iloc[0]
        print(
            f"{name}: reward {mean['total_reward']:.2f} +/- {std['total_reward']:.2f}, "
            f"cost {mean['avg_cost']:.2f}, SLA {mean['sla_violation_pct']:.2f}%, "
            f"actions {mean['scaling_actions']:.1f}"
        )


if __name__ == "__main__":
    main()
