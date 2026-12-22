"""Evaluate tagged Lagrangian PPO tuning models on randomised-training seeds 13-29."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
from stable_baselines3 import PPO

from src.agents.obs_variants import make_obs_variant
from src.agents.randomized_env import RandomizedWorkloadEnv
from src.env.autoscale_env import load_config
from src.eval.model_guard import assert_full_models
from src.eval.robust_eval import ROBUST_STEPS
from src.eval.rollout import evaluate_policy

MODELS_DIR = Path("results/models")
OUT_CSV = Path("results/logs/lagrangian_tuning.csv")
TUNE_EVAL_SEEDS = list(range(13, 30))


GRID = ["eta1", "eta5", "eta25", "eta100"]
TRAIN_SEEDS = [10, 11, 12]


def select_eta(df: pd.DataFrame) -> tuple[int, str]:
    """Apply Revision 5.1 only to the complete grid, refusing unresolved ties."""
    expected = {(tag, seed) for tag in GRID for seed in TRAIN_SEEDS}
    if len(df) != len(expected) or set(zip(df.tag, df.model_seed)) != expected:
        raise ValueError("Missing or duplicate tuning models")
    if not df[["sla_violation_pct", "avg_cost"]].apply(lambda col: col.map(math.isfinite)).all().all():
        raise ValueError("Non-finite tuning measurements")
    groups = df.groupby("tag")
    eligible = groups.sla_violation_pct.max() < 5
    if eligible.any():
        scores = groups.avg_cost.mean()[eligible]
        reason = "lowest mean cost among rates with all three SLA percentages below 5"
    else:
        scores = groups.sla_violation_pct.mean()
        reason = "lowest mean SLA percentage because no rate qualified"
    winners = scores[scores == scores.min()]
    if len(winners) != 1:
        raise ValueError(f"Unresolved tie: {winners.index.tolist()}")
    return int(winners.index[0][3:]), reason


def evaluate_tagged_models(
    tags: list[str],
    seeds: list[int],
    variant: str = "plus",
    models_dir: Path = MODELS_DIR,
) -> pd.DataFrame:
    """Evaluate each tagged model on randomised-training episodes (seeds 13-29)."""
    config: dict[str, Any] = load_config("configs/config.yaml")

    def _factory(_mode: str) -> Any:
        env = RandomizedWorkloadEnv(config=config, seed=TUNE_EVAL_SEEDS[0], mode="randomized")
        return make_obs_variant(env, variant=variant)

    rows: list[dict[str, Any]] = []
    for tag in tags:
        for seed in seeds:
            model_path = models_dir / f"ppo_seed{seed}_lagrangian_{tag}.zip"
            meta = json.loads(model_path.with_suffix(".json").read_text(encoding="utf8"))
            if (meta["seed"], meta["lambda_lr"], meta["lambda_max"], meta["variant"],
                    meta["workload"]) != (seed, int(tag[3:]), 100, variant, "randomized"):
                raise ValueError(f"Unexpected model metadata for {model_path}")
            assert_full_models([model_path], min_timesteps=ROBUST_STEPS)
            model = PPO.load(str(model_path), device="cpu")
            df = evaluate_policy(_factory, model, TUNE_EVAL_SEEDS, mode="randomized")
            mean_row = df[df["seed"] == "mean"].iloc[0]
            rows.append(
                {
                    "tag": tag,
                    "model_seed": int(seed),
                    "model": model_path.name,
                    "sla_violation_pct": float(mean_row["sla_violation_pct"]),
                    "avg_cost": float(mean_row["avg_cost"]),
                    "reward_excl_scale": float(mean_row["reward_excl_scale"]),
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Lagrangian tuning evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate Lagrangian tuning models.")
    parser.add_argument(
        "--tags",
        nargs="+",
        default=GRID, choices=GRID,
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=TRAIN_SEEDS, choices=TRAIN_SEEDS)
    parser.add_argument("--variant", default="plus")
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    return parser.parse_args()


def main() -> None:
    """Run tuning evaluation and write results/logs/lagrangian_tuning.csv."""
    args = parse_args()
    if sorted(args.tags) != sorted(GRID) or sorted(args.seeds) != TRAIN_SEEDS or args.variant != "plus":
        raise ValueError("Selection requires the registered plus grid")
    df = evaluate_tagged_models(tags=args.tags, seeds=args.seeds, variant=args.variant)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False, mode="x")
    print(args.out_csv.read_text())
    eta, reason = select_eta(df)
    print(f"Selected eta={eta}: {reason}")
    print(f"Wrote {len(df)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
