"""Compare tuned baselines with the existing RL models on fresh seeds."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
from stable_baselines3 import DQN, PPO

from src.baselines.registry import build_baseline
from src.env.autoscale_env import AutoscaleEnv, load_config
from src.eval.compare_report import (
    EVAL_SEEDS,
    LOG_DIR,
    MODES,
    REWARDS,
    conclusion,
    reward_config,
    table_md,
)
from src.eval.full_eval import METRICS, _eval_rl_group
from src.eval.model_guard import print_inventory
from src.eval.rollout import evaluate_policy

TUNED_DIR = LOG_DIR / "baselines_tuned"
TRAIN_SEEDS = [0, 1, 2, 3, 4]
NAMES = [
    "threshold",
    "hpa_style",
    "target_tracking",
    "step_scaling",
    "scheduled",
    "predictive",
    "static",
]
LABELS = {
    "threshold": "Threshold",
    "hpa_style": "HPA-style",
    "target_tracking": "Target-tracking",
    "step_scaling": "Step-scaling",
    "scheduled": "Scheduled",
    "predictive": "Predictive",
    "static": "Static",
}


def _tuned_params(name: str, mode: str, reward: str) -> dict[str, Any]:
    """Load tuned parameters for one baseline, workload, and reward."""
    path = TUNED_DIR / f"{name}_{mode}_{reward}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing '{path}'. Run src.baselines.tune_all.")
    return json.loads(path.read_text(encoding="utf-8"))["params"]


def _finish(row: dict[str, Any], mean_row: Any, std_row: Any) -> dict[str, Any]:
    """Add metrics and the constraint flag to a comparison row."""
    for m in METRICS:
        row[f"{m}_mean"] = float(mean_row[m])
        row[f"{m}_std"] = float(std_row[m])
    row["constraint_satisfied"] = bool(mean_row["sla_violation_pct"] < 5.0)
    return row


def _baseline_row(
    config: dict[str, Any],
    mode: str,
    reward: str,
    label: str,
    variant: str,
    policy: Any,
) -> dict[str, Any]:
    """Evaluate one baseline variant on the fresh eval seeds."""
    env_factory = lambda m: AutoscaleEnv(config=config, mode=m)
    df = evaluate_policy(env_factory, policy, EVAL_SEEDS, mode=mode)
    row = {
        "mode": mode, "reward": reward, "policy": label,
        "variant": variant, "n": len(EVAL_SEEDS),
    }
    return _finish(
        row,
        df[df["seed"] == "mean"].iloc[0],
        df[df["seed"] == "std"].iloc[0],
    )


def _rl_rows(
    config: dict[str, Any], mode: str, reward: str
) -> list[dict[str, Any]]:
    """Evaluate the existing RL models and average across model seeds."""
    models_dir = Path("results/models")
    if reward == "stable":
        suffix = str(config["stable"]["model_suffix"])
        groups = [("DQN_stable", DQN, "dqn"), ("PPO_stable", PPO, "ppo")]
    else:
        suffix = ""
        groups = [("DQN", DQN, "dqn"), ("PPO", PPO, "ppo")]

    env_factory = lambda m: AutoscaleEnv(config=config, mode=m)
    rows: list[dict[str, Any]] = []
    for label, algo_cls, stem in groups:
        paths = [models_dir / f"{stem}_seed{s}{suffix}.zip" for s in TRAIN_SEEDS]
        existing = [p for p in paths if p.exists()]
        if not existing:
            continue
        means, stds, _ = _eval_rl_group(
            algo_cls, existing, env_factory, EVAL_SEEDS, mode
        )
        row: dict[str, Any] = {
            "mode": mode,
            "reward": reward,
            "policy": label,
            "variant": "rl",
            "n": len(existing),
        }
        for m in METRICS:
            row[f"{m}_mean"] = means[m]
            row[f"{m}_std"] = stds[m]
        row["constraint_satisfied"] = bool(means["sla_violation_pct"] < 5.0)
        rows.append(row)
    return rows


def _table_rows(
    config: dict[str, Any],
    mode: str,
    reward: str,
    profile: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build every baseline variant and RL row for one table."""
    rows: list[dict[str, Any]] = []
    for name in NAMES:
        label = LABELS[name]
        rows.append(
            _baseline_row(
                config, mode, reward, label, "defaults",
                build_baseline(name, config=config, profile=profile),
            )
        )
        if name == "threshold":
            # One definition only: the canonical train/default tuned threshold,
            # also used for the unseen and stable tables (no peeking).
            rows.append(
                _baseline_row(
                    config, mode, reward, label, "tuned",
                    build_baseline(
                        name, params=_tuned_params(name, "train", "default"),
                        config=config, profile=profile,
                    ),
                )
            )
            continue
        rows.append(
            _baseline_row(
                config, mode, reward, label, f"tuned: {mode}",
                build_baseline(
                    name, params=_tuned_params(name, mode, reward),
                    config=config, profile=profile,
                ),
            )
        )
        if mode == "unseen":
            rows.append(
                _baseline_row(
                    config, mode, reward, label, "tuned: train",
                    build_baseline(
                        name, params=_tuned_params(name, "train", reward),
                        config=config, profile=profile,
                    ),
                )
            )
    rows.extend(_rl_rows(config, mode, reward))
    return rows


def main() -> None:
    """Build all four comparison tables, save CSV and Markdown, and print."""
    config = load_config("configs/config.yaml")
    print_inventory(sorted(Path("results/models").glob("*.zip")))
    from src.baselines.profile import load_profile

    profile = load_profile(config, mode="train")
    all_rows: list[dict[str, Any]] = []

    for mode in MODES:
        for reward in REWARDS:
            cfg = reward_config(config, reward)
            rows = _table_rows(cfg, mode, reward, profile)
            all_rows.extend(rows)
            title = f"{mode.capitalize()} workload, {reward} reward"
            print("\n" + table_md(rows, title))
            print("\n".join(conclusion(rows, title)))

    df = pd.DataFrame(all_rows)
    df.to_csv(LOG_DIR / "baseline_comparison.csv", index=False)
    md = "# Tuned Baseline Comparison\n\n"
    for mode in MODES:
        for reward in REWARDS:
            subset = [
                r for r in all_rows
                if r["mode"] == mode and r["reward"] == reward
            ]
            md += table_md(
                subset, f"{mode.capitalize()} workload, {reward} reward"
            ) + "\n"
    (LOG_DIR / "baseline_comparison.md").write_text(md, encoding="utf-8")
    print(f"\nSaved {LOG_DIR / 'baseline_comparison.csv'} and .md")


if __name__ == "__main__":
    main()
