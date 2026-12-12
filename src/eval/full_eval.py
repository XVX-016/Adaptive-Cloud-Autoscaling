"""Full evaluation of baseline, DQN, PPO, and nosafety ablation models."""

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from stable_baselines3 import DQN, PPO

from src.baselines.load_tuned import load_tuned_baseline
from src.env.autoscale_env import AutoscaleEnv, load_config
from src.eval.model_guard import assert_full_models, print_inventory
from src.eval.rollout import evaluate_policy

METRICS = [
    "total_reward",
    "reward_excl_scale",
    "avg_cost",
    "avg_latency",
    "sla_violation_pct",
    "scaling_actions",
    "scale_flips",
]


def _eval_rl_group(
    algo_cls: Any,
    model_paths: list[Path],
    env_factory: Any,
    eval_seeds: list[int],
    mode: str,
) -> tuple[dict[str, float], dict[str, float], list[dict[str, Any]]]:
    """Evaluate a group of RL model seeds; return across-seed mean, std, and per-seed rows."""
    assert_full_models(model_paths)
    per_model_means: list[dict[str, Any]] = []
    for path in model_paths:
        model = algo_cls.load(path, device="cpu")
        df = evaluate_policy(env_factory, model, eval_seeds, mode=mode)
        mean_row = df[df["seed"] == "mean"].iloc[0]
        row = {"model": path.stem, "mode": mode}
        for m in METRICS:
            row[m] = float(mean_row[m])
        per_model_means.append(row)

    group_df = pd.DataFrame(per_model_means)
    means = {m: float(group_df[m].mean()) for m in METRICS}
    stds = {m: float(group_df[m].std(ddof=0)) for m in METRICS}
    return means, stds, per_model_means


def _eval_baseline(
    config: dict[str, Any],
    env_factory: Any,
    eval_seeds: list[int],
    mode: str,
    baseline_path: str | Path = "results/logs/best_baseline.json",
) -> tuple[dict[str, float], dict[str, float]]:
    """Evaluate tuned threshold baseline across eval seeds."""
    policy = load_tuned_baseline(config, path=baseline_path)
    df = evaluate_policy(env_factory, policy, eval_seeds, mode=mode)
    mean_row = df[df["seed"] == "mean"].iloc[0]
    std_row = df[df["seed"] == "std"].iloc[0]
    means = {m: float(mean_row[m]) for m in METRICS}
    stds = {m: float(std_row[m]) for m in METRICS}
    return means, stds


def _format_markdown_table(
    summary_df: pd.DataFrame, mode: str, title: str | None = None
) -> str:
    """Format a markdown table for a single evaluation mode."""
    sub = summary_df[summary_df["mode"] == mode]
    heading = title if title is not None else f"{mode.capitalize()} Mode"
    lines = [
        f"## {heading}",
        "",
        "| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in sub.iterrows():
        lines.append(
            f"| {r['policy']} "
            f"| {r['total_reward_mean']:.2f} +/- {r['total_reward_std']:.2f} "
            f"| {r['reward_excl_scale_mean']:.2f} +/- {r['reward_excl_scale_std']:.2f} "
            f"| {r['avg_cost_mean']:.2f} +/- {r['avg_cost_std']:.2f} "
            f"| {r['avg_latency_mean']:.2f} +/- {r['avg_latency_std']:.2f} "
            f"| {r['sla_violation_pct_mean']:.2f} +/- {r['sla_violation_pct_std']:.2f} "
            f"| {r['scaling_actions_mean']:.2f} +/- {r['scaling_actions_std']:.2f} "
            f"| {r['scale_flips_mean']:.2f} +/- {r['scale_flips_std']:.2f} "
            f"| {r['constraint_satisfied']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_full_eval(config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """Run full evaluation across train and unseen modes and save CSV/Markdown."""
    config = load_config(config_path)
    eval_seeds: list[int] = [int(s) for s in config["train"]["eval_seeds"]]
    train_seeds: list[int] = [int(s) for s in config["train"]["train_seeds"]]
    models_dir = Path("results/models")
    logs_dir = Path("results/logs")
    logs_dir.mkdir(parents=True, exist_ok=True)

    env_factory = lambda mode: AutoscaleEnv(config=config, mode=mode)

    summary_rows: list[dict[str, Any]] = []
    long_rows: list[dict[str, Any]] = []
    per_seed_rows: list[dict[str, Any]] = []

    groups: list[tuple[str, Any, list[Path]]] = [
        ("DQN", DQN, [models_dir / f"dqn_seed{s}.zip" for s in train_seeds]),
        ("PPO", PPO, [models_dir / f"ppo_seed{s}.zip" for s in train_seeds]),
        (
            "DQN (no safety)",
            DQN,
            [models_dir / f"dqn_seed{s}_nosafety.zip" for s in train_seeds],
        ),
        (
            "PPO (no safety)",
            PPO,
            [models_dir / f"ppo_seed{s}_nosafety.zip" for s in train_seeds],
        ),
    ]

    suffix = str(config.get("stable", {}).get("model_suffix", "_stable"))
    base_paths = [p for _name, _cls, paths in groups for p in paths if p.exists()]
    stable_paths = [
        models_dir / f"{stem}_seed{s}{suffix}.zip"
        for stem in ("dqn", "ppo")
        for s in train_seeds
        if (models_dir / f"{stem}_seed{s}{suffix}.zip").exists()
    ]
    print_inventory(base_paths + stable_paths)

    for mode in ["train", "unseen"]:
        b_mean, b_std = _eval_baseline(config, env_factory, eval_seeds, mode)
        row: dict[str, Any] = {
            "mode": mode,
            "policy": "Threshold",
            "constraint_satisfied": b_mean["sla_violation_pct"] < 5.0,
        }
        for m in METRICS:
            row[f"{m}_mean"] = b_mean[m]
            row[f"{m}_std"] = b_std[m]
            long_rows.append(
                {
                    "mode": mode,
                    "policy": "Threshold",
                    "metric": m,
                    "mean": b_mean[m],
                    "std": b_std[m],
                    "constraint_satisfied": b_mean["sla_violation_pct"] < 5.0,
                }
            )
        summary_rows.append(row)

        if mode == "unseen":
            unseen_base_path = Path("results/logs/best_baseline_unseen.json")
            if not unseen_base_path.exists():
                raise FileNotFoundError(
                    f"Missing '{unseen_base_path}'. Run: python -m src.baselines.tune_baseline --mode unseen"
                )
            u_mean, u_std = _eval_baseline(
                config,
                env_factory,
                eval_seeds,
                mode,
                baseline_path=unseen_base_path,
            )
            u_row: dict[str, Any] = {
                "mode": mode,
                "policy": "Threshold (tuned on unseen)",
                "constraint_satisfied": u_mean["sla_violation_pct"] < 5.0,
            }
            for m in METRICS:
                u_row[f"{m}_mean"] = u_mean[m]
                u_row[f"{m}_std"] = u_std[m]
                long_rows.append(
                    {
                        "mode": mode,
                        "policy": "Threshold (tuned on unseen)",
                        "metric": m,
                        "mean": u_mean[m],
                        "std": u_std[m],
                        "constraint_satisfied": u_mean["sla_violation_pct"] < 5.0,
                    }
                )
            summary_rows.append(u_row)

        for name, algo_cls, paths in groups:
            existing = [p for p in paths if p.exists()]
            if not existing:
                continue
            means, stds, seed_means = _eval_rl_group(
                algo_cls, existing, env_factory, eval_seeds, mode
            )
            for sm in seed_means:
                per_seed_rows.append({"policy": name, **sm})
            satisfied = means["sla_violation_pct"] < 5.0
            r_dict: dict[str, Any] = {
                "mode": mode,
                "policy": name,
                "constraint_satisfied": satisfied,
            }
            for m in METRICS:
                r_dict[f"{m}_mean"] = means[m]
                r_dict[f"{m}_std"] = stds[m]
                long_rows.append(
                    {
                        "mode": mode,
                        "policy": name,
                        "metric": m,
                        "mean": means[m],
                        "std": stds[m],
                        "constraint_satisfied": satisfied,
                    }
                )
            summary_rows.append(r_dict)

    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(logs_dir / "final_results.csv", index=False)
    if per_seed_rows:
        pd.DataFrame(per_seed_rows).to_csv(
            logs_dir / "final_results_per_seed.csv", index=False
        )

    summary_df = pd.DataFrame(summary_rows)
    md_text = "# Final Evaluation Results\n\n"
    md_text += _format_markdown_table(summary_df, "train")
    md_text += "\n"
    md_text += _format_markdown_table(summary_df, "unseen")

    stable_summary, stable_long = _run_stable_section(
        config, eval_seeds, train_seeds, models_dir
    )
    if not stable_summary.empty:
        stable_long.to_csv(logs_dir / "stable_results.csv", index=False)
        md_text += "\n" + _format_markdown_table(
            stable_summary, "train", title="Stable (Train Mode)"
        )
        md_text += "\n" + _format_markdown_table(
            stable_summary, "unseen", title="Stable (Unseen Mode)"
        )

    (logs_dir / "final_results.md").write_text(md_text, encoding="utf-8")

    print(md_text)
    return long_df


def _run_stable_section(
    config: dict[str, Any],
    eval_seeds: list[int],
    train_seeds: list[int],
    models_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate re-tuned threshold, DQN_stable, and PPO_stable under stable reward."""
    import copy

    stable_cfg = copy.deepcopy(config)
    stable_cfg["reward"]["w_scale"] = float(stable_cfg["stable"]["w_scale"])
    suffix = str(stable_cfg.get("stable", {}).get("model_suffix", "_stable"))
    env_factory = lambda mode: AutoscaleEnv(config=stable_cfg, mode=mode)

    summary_rows: list[dict[str, Any]] = []
    long_rows: list[dict[str, Any]] = []
    base_path = Path("results/logs/best_baseline_stable.json")

    stable_groups: list[tuple[str, Any, list[Path]]] = [
        ("DQN_stable", DQN, [models_dir / f"dqn_seed{s}{suffix}.zip" for s in train_seeds]),
        ("PPO_stable", PPO, [models_dir / f"ppo_seed{s}{suffix}.zip" for s in train_seeds]),
    ]

    for mode in ["train", "unseen"]:
        if base_path.exists():
            b_mean, b_std = _eval_baseline(
                stable_cfg, env_factory, eval_seeds, mode, baseline_path=base_path
            )
            satisfied = b_mean["sla_violation_pct"] < 5.0
            row: dict[str, Any] = {
                "mode": mode,
                "policy": "Threshold (stable)",
                "constraint_satisfied": satisfied,
            }
            for m in METRICS:
                row[f"{m}_mean"] = b_mean[m]
                row[f"{m}_std"] = b_std[m]
                long_rows.append(
                    {
                        "mode": mode,
                        "policy": "Threshold (stable)",
                        "metric": m,
                        "mean": b_mean[m],
                        "std": b_std[m],
                        "constraint_satisfied": satisfied,
                    }
                )
            summary_rows.append(row)

        for name, algo_cls, paths in stable_groups:
            existing = [p for p in paths if p.exists()]
            if not existing:
                continue
            means, stds, _ = _eval_rl_group(
                algo_cls, existing, env_factory, eval_seeds, mode
            )
            satisfied = means["sla_violation_pct"] < 5.0
            r_dict: dict[str, Any] = {
                "mode": mode,
                "policy": name,
                "constraint_satisfied": satisfied,
            }
            for m in METRICS:
                r_dict[f"{m}_mean"] = means[m]
                r_dict[f"{m}_std"] = stds[m]
                long_rows.append(
                    {
                        "mode": mode,
                        "policy": name,
                        "metric": m,
                        "mean": means[m],
                        "std": stds[m],
                        "constraint_satisfied": satisfied,
                    }
                )
            summary_rows.append(r_dict)

    return pd.DataFrame(summary_rows), pd.DataFrame(long_rows)


if __name__ == "__main__":
    run_full_eval()
