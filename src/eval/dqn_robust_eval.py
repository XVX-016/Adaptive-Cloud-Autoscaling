"""Evaluate 5-seed DQN randomized variants on train, unseen, shift_a, and shift_b."""

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from stable_baselines3 import DQN

from src.env.autoscale_env import load_config
from src.eval.model_guard import assert_full_models
from src.eval.robust_eval import EVAL_SEEDS, MODES, ROBUST_STEPS, closed_stats, make_env_factory
from src.eval.robust_report import METRICS
from src.eval.rollout import evaluate_policy

MODELS_DIR = Path("results/models")
OUT_CSV = Path("results/logs/robust_comparison_dqn.csv")
VARIANTS = ["base", "no_time", "plus"]
SEEDS = [0, 1, 2, 3, 4]
MODE_LABELS = {
    "train": "train",
    "unseen": "unseen",
    "heldout:shift_a": "shift_a",
    "heldout:shift_b": "shift_b",
}


def _model_paths(variant: str, seeds: list[int]) -> list[Path]:
    """Return the 5 model paths for a DQN randomized variant."""
    suffix = "fixed300k" if variant == "fixed300k" else f"rand_{variant}"
    return [MODELS_DIR / f"dqn_seed{s}_{suffix}.zip" for s in seeds]


def evaluate_variant(config: dict[str, Any], variant: str, seeds: list[int] = SEEDS) -> list[dict[str, Any]]:
    """Evaluate all 5 seeds of a DQN randomized variant across all 4 workloads."""
    paths = _model_paths(variant, seeds)
    assert_full_models(paths, min_timesteps=ROBUST_STEPS)
    fixed = variant == "fixed300k"
    variant = "base" if fixed else variant
    models = [DQN.load(str(p), device="cpu") for p in paths]
    rows: list[dict[str, Any]] = []
    for workload in MODES:
        factory = make_env_factory(config, workload, variant)
        seed_means: list[dict[str, float]] = []
        for model in models:
            df = evaluate_policy(factory, model, EVAL_SEEDS, mode=workload)
            means, _ = closed_stats(df)
            seed_means.append(means)

        per_seed_df = pd.DataFrame(seed_means)
        u5 = int((per_seed_df["sla_violation_pct"] < 5.0).sum())
        row: dict[str, Any] = {
            "mode": MODE_LABELS[workload],
            "policy": "DQN_fixed300k" if fixed else f"DQN_rand_{variant}",
            "variant": variant,
            "n_seeds": len(seeds),
            "seeds_under_5": u5,
            "constraint_satisfied": bool(per_seed_df["sla_violation_pct"].mean() < 5.0),
        }
        for m in METRICS:
            row[f"{m}_mean"] = float(per_seed_df[m].mean())
            row[f"{m}_std"] = float(per_seed_df[m].std(ddof=0))
        rows.append(row)
    return rows


def main() -> None:
    """Run 5-seed DQN robust evaluation and write robust_comparison_dqn.csv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-zero-only", action="store_true", help="Preview only, no CSV")
    from src.eval.seed_study import DEFAULT, add_seeds, evaluate

    add_seeds(parser)
    args = parser.parse_args()
    preview = args.seed_zero_only
    if sorted(args.model_seeds) != DEFAULT:
        if preview:
            parser.error("Choose either seed-zero preview or a model-seed study")
        evaluate("dqn", args.model_seeds)
        return
    config = load_config("configs/config.yaml")
    all_rows: list[dict[str, Any]] = []
    for variant in (VARIANTS if preview else [*VARIANTS, "fixed300k"]):
        all_rows.extend(evaluate_variant(config, variant, [0] if preview else SEEDS))
    if preview:
        print(pd.DataFrame(all_rows).to_csv(index=False), end="")
        return
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(OUT_CSV, index=False, mode="x")
    print(f"Wrote {len(all_rows)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
