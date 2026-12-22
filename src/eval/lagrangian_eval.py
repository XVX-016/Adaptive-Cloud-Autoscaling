"""Evaluate Lagrangian PPO models on train, unseen, shift_a, and shift_b."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
from stable_baselines3 import PPO

from src.env.autoscale_env import load_config
from src.eval.model_guard import assert_full_models
from src.eval.robust_eval import EVAL_SEEDS, MODES, ROBUST_STEPS, make_env_factory
from src.eval.rollout import evaluate_policy

MODELS_DIR = Path("results/models")
OUT_CSV = Path("results/logs/lagrangian_comparison.csv")


def _read_final_lambda(model_path: Path) -> float:
    """Require the recorded multiplier for every training seed."""
    data = json.loads(model_path.with_suffix(".json").read_text(encoding="utf8"))
    return float(data["final_lambda"])


def evaluate_lagrangian(
    models_dir: Path = MODELS_DIR,
    out_csv: Path = OUT_CSV,
    config_path: str = "configs/config.yaml",
) -> pd.DataFrame:
    """Evaluate the five final models using the standard reward."""
    model_paths = [models_dir / f"ppo_seed{i}_lagrangian_final.zip" for i in range(5)]
    assert_full_models(model_paths, min_timesteps=ROBUST_STEPS)

    config: dict[str, Any] = load_config(config_path)
    config["reward"]["w_scale"] = float(config["stable"]["w_scale"])

    rows: list[dict[str, Any]] = []
    for model_seed, path in enumerate(model_paths):
        final_lambda = _read_final_lambda(path)
        model = PPO.load(str(path), device="cpu")

        for mode in MODES:
            mode_label = mode.split(":", 1)[1] if mode.startswith("heldout:") else mode
            res = evaluate_policy(
                make_env_factory(config, mode, variant="plus"),
                model, EVAL_SEEDS,
                mode=mode,
            )
            res = res.loc[res["seed"] == "mean"].iloc[0]
            rows.append(
                {
                    "policy": "PPO_lagrangian",
                    "model_seed": model_seed,
                    "mode": mode_label,
                    "total_reward": float(res["total_reward"]),
                    "reward_excl_scale": float(res["reward_excl_scale"]),
                    "avg_cost": float(res["avg_cost"]),
                    "avg_latency": float(res["avg_latency"]),
                    "sla_violation_pct": float(res["sla_violation_pct"]),
                    "scaling_actions": float(res["scaling_actions"]),
                    "final_lambda": final_lambda,
                }
            )

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, mode="x")
    return df


def main() -> None:
    """CLI entry point for Lagrangian PPO evaluation."""
    df = evaluate_lagrangian()
    print(f"Wrote {len(df)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
