"""Grid search tuner for the threshold autoscaler baseline."""

import argparse
import json
from pathlib import Path
from typing import Any

from src.baselines.threshold_autoscaler import ThresholdAutoscaler
from src.env.autoscale_env import AutoscaleEnv, load_config
from src.eval.rollout import evaluate_policy


def tune_threshold_baseline(
    config_path: str = "configs/config.yaml",
    output_path: str | None = None,
    mode: str = "train",
    stable: bool = False,
) -> dict[str, Any]:
    """Grid search threshold params on seeds 0-4 and save best to JSON."""
    if output_path is None:
        if stable:
            output_path = "results/logs/best_baseline_stable.json"
        else:
            output_path = (
                "results/logs/best_baseline_unseen.json"
                if mode == "unseen"
                else "results/logs/best_baseline.json"
            )
    config = load_config(config_path)
    if stable:
        config["reward"]["w_scale"] = float(config["stable"]["w_scale"])
    seeds = [0, 1, 2, 3, 4]
    ranges = config["baselines"]["threshold"]["search_ranges"]
    up_grid = [float(v) for v in ranges["up_thr"]]
    down_grid = [float(v) for v in ranges["down_thr"]]
    cooldown_grid = [int(v) for v in ranges["cooldown"]]

    def env_factory(mode: str) -> AutoscaleEnv:
        return AutoscaleEnv(config=config, mode=mode)

    candidates: list[dict[str, Any]] = []
    for up_thr in up_grid:
        for down_thr in down_grid:
            if down_thr >= up_thr:
                continue
            for cooldown in cooldown_grid:
                policy = ThresholdAutoscaler(up_thr, down_thr, cooldown)
                df = evaluate_policy(env_factory, policy, seeds, mode=mode)
                mean_row = df[df["seed"] == "mean"].iloc[0]
                candidates.append(
                    {
                        "scale_up_threshold": up_thr,
                        "scale_down_threshold": down_thr,
                        "cooldown_steps": cooldown,
                        "mean_reward": float(mean_row["total_reward"]),
                        "mean_sla_violation_pct": float(
                            mean_row["sla_violation_pct"]
                        ),
                        "mean_cost": float(mean_row["avg_cost"]),
                        "mean_latency": float(mean_row["avg_latency"]),
                    }
                )

    feasible = [c for c in candidates if c["mean_sla_violation_pct"] < 5.0]
    if feasible:
        best = max(feasible, key=lambda c: c["mean_reward"])
    else:
        best = min(candidates, key=lambda c: c["mean_sla_violation_pct"])

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)

    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune threshold baseline.")
    parser.add_argument("--mode", choices=["train", "unseen"], default="train")
    parser.add_argument(
        "--stable",
        action="store_true",
        help="Tune under the stable scaling-penalty reward.",
    )
    args = parser.parse_args()
    best_params = tune_threshold_baseline(mode=args.mode, stable=args.stable)
    print(f"Best baseline ({args.mode}):", json.dumps(best_params, indent=2))
