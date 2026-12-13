"""Task-32 diagnostic: compare three threshold parameter sets on fresh seeds."""

import numpy as np

from src.baselines.threshold_autoscaler import ThresholdAutoscaler
from src.env.autoscale_env import AutoscaleEnv, load_config
from src.eval.rollout import evaluate_policy

TUNE_SEEDS = [0, 1, 2, 3, 4]
EVAL_SEEDS = [100, 101, 102, 103, 104]


def reproduce_old_random_pick(config: dict) -> tuple[dict, dict]:
    """Rebuild the old 300-sample random search for threshold on train/default."""
    ranges = config["baselines"]["threshold"]["search_ranges"]
    rng = np.random.default_rng(int(config["baselines"]["tune"]["seed"]))
    keys = ["up_thr", "down_thr", "cooldown"]
    candidates: list[dict] = []
    while len(candidates) < 300:
        params = {k: ranges[k][int(rng.integers(0, len(ranges[k])))] for k in keys}
        if params["down_thr"] >= params["up_thr"]:
            continue
        candidates.append(params)

    env_factory = lambda m: AutoscaleEnv(config=config, mode=m)
    best: tuple[dict, dict] | None = None
    for params in candidates:
        policy = ThresholdAutoscaler(
            float(params["up_thr"]), float(params["down_thr"]), int(params["cooldown"])
        )
        df = evaluate_policy(env_factory, policy, TUNE_SEEDS, mode="train")
        mean_row = df[df["seed"] == "mean"].iloc[0]
        stats = {
            "reward": float(mean_row["total_reward"]),
            "sla": float(mean_row["sla_violation_pct"]),
        }
        if stats["sla"] >= 5.0:
            continue
        if best is None or stats["reward"] > best[1]["reward"]:
            best = (params, stats)
    assert best is not None
    return best[0], best[1]


def report(config: dict, label: str, params: dict) -> None:
    """Print mean +/- std of reward, cost and SLA on tuning and eval seeds."""
    policy = ThresholdAutoscaler(
        float(params["up_thr"]), float(params["down_thr"]), int(params["cooldown"])
    )
    env_factory = lambda m: AutoscaleEnv(config=config, mode=m)
    print(
        f"{label}: up={params['up_thr']} down={params['down_thr']} "
        f"cooldown={params['cooldown']}"
    )
    for name, seeds in (("tuning 0-4", TUNE_SEEDS), ("eval 100-104", EVAL_SEEDS)):
        df = evaluate_policy(env_factory, policy, seeds, mode="train")
        mean_row = df[df["seed"] == "mean"].iloc[0]
        std_row = df[df["seed"] == "std"].iloc[0]
        print(
            f"  {name:12s} reward={mean_row['total_reward']:.2f} "
            f"+/- {std_row['total_reward']:.2f} | "
            f"reward_excl={mean_row['reward_excl_scale']:.2f} "
            f"+/- {std_row['reward_excl_scale']:.2f} | "
            f"cost={mean_row['avg_cost']:.2f} +/- {std_row['avg_cost']:.2f} | "
            f"SLA={mean_row['sla_violation_pct']:.2f} "
            f"+/- {std_row['sla_violation_pct']:.2f}%"
        )


def main() -> None:
    """Run the three-way threshold diagnostic."""
    config = load_config("configs/config.yaml")
    old = {"up_thr": 0.55, "down_thr": 0.15, "cooldown": 1}
    grid = {"up_thr": 0.9, "down_thr": 0.1, "cooldown": 1}
    random_pick, random_tune = reproduce_old_random_pick(config)

    report(config, "(a) old 0.55/0.15/1", old)
    report(config, "(b) grid-search best (Task 26)", grid)
    report(config, "(c) random-search pick", random_pick)
    print(
        f"\n(c) tuning-seed score: reward={random_tune['reward']:.2f}, "
        f"SLA={random_tune['sla']:.2f}%"
    )


if __name__ == "__main__":
    main()
