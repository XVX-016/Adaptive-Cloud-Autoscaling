"""Plotting utilities for autoscaling evaluation results."""

from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import DQN, PPO

from src.env.autoscale_env import AutoscaleEnv, load_config
from src.eval.rollout import evaluate_policy

PLOTS_DIR = Path("results/plots")
LOGS_DIR = Path("results/logs")
COLORS = {"Threshold": "#4c72b0", "DQN": "#dd8452", "PPO": "#55a868"}


def _set_style() -> None:
    """Configure readable matplotlib defaults."""
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})


def _clipped_yerr(means: list[float], stds: list[float], clip_zero: bool) -> Any:
    """Return symmetric yerr or [lower_clipped_at_0, upper] for non-negative metrics."""
    if not clip_zero:
        return stds
    lower = [min(m, s) for m, s in zip(means, stds)]
    return [lower, stds]


def _overlay_seed_dots(
    ax: plt.Axes,
    seed_df: pd.DataFrame | None,
    policies: list[str],
    x_positions: list[float],
    mode: str,
    metric: str,
) -> None:
    """Overlay individual model-seed values as black dots on bar charts."""
    if seed_df is None or seed_df.empty:
        return
    for x_pos, pol in zip(x_positions, policies):
        vals = seed_df[(seed_df["mode"] == mode) & (seed_df["policy"] == pol)][metric]
        if not vals.empty:
            ax.scatter(
                [x_pos] * len(vals),
                vals.to_numpy(),
                color="black",
                s=18,
                zorder=4,
                alpha=0.75,
            )


def plot_learning_curves(final_df: pd.DataFrame) -> Path:
    """Plot mean +/- std learning curves for DQN and PPO with baseline line."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for algo, label in [("dqn", "DQN"), ("ppo", "PPO")]:
        files = [
            p for p in sorted(LOGS_DIR.glob(f"{algo}_seed*.csv")) if "nosafety" not in p.stem
        ]
        if not files:
            continue
        merged = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        grouped = merged.groupby("timestep")["mean_reward"]
        ts = grouped.mean().index.to_numpy()
        mean = grouped.mean().to_numpy()
        std = grouped.std(ddof=0).fillna(0.0).to_numpy()
        ax.plot(ts, mean, label=label, color=COLORS[label], linewidth=2)
        ax.fill_between(ts, mean - std, mean + std, color=COLORS[label], alpha=0.2)

    base = final_df[
        (final_df["mode"] == "train")
        & (final_df["policy"] == "Threshold")
        & (final_df["metric"] == "total_reward")
    ]
    if not base.empty:
        ax.axhline(
            float(base["mean"].iloc[0]),
            color=COLORS["Threshold"],
            linestyle="--",
            linewidth=1.5,
            label="Threshold (tuned)",
        )
    ax.set_ylim(-6000, 0)
    ax.set_title("Learning Curves (Train Mode)")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Mean Episode Reward")
    ax.legend()
    ax.grid(alpha=0.3)
    out = PLOTS_DIR / "learning_curves.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_comparison_bars(
    final_df: pd.DataFrame, seed_df: pd.DataFrame | None = None
) -> Path:
    """Plot 2x2 comparison bar chart for Threshold, DQN, and PPO in train mode."""
    policies = ["Threshold", "DQN", "PPO"]
    metrics = [
        ("total_reward", "Total Reward"),
        ("avg_cost", "Avg Cost"),
        ("avg_latency", "Avg Latency (ms)"),
        ("sla_violation_pct", "SLA Violation (%)"),
    ]
    sub = final_df[(final_df["mode"] == "train") & (final_df["policy"].isin(policies))]
    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    for ax, (m, title) in zip(axes.flat, metrics):
        means = [float(sub[(sub["policy"] == p) & (sub["metric"] == m)]["mean"].iloc[0]) for p in policies]
        stds = [float(sub[(sub["policy"] == p) & (sub["metric"] == m)]["std"].iloc[0]) for p in policies]
        yerr = _clipped_yerr(means, stds, clip_zero=(m == "sla_violation_pct"))
        ax.bar(policies, means, yerr=yerr, capsize=4, color=[COLORS[p] for p in policies])
        _overlay_seed_dots(ax, seed_df, policies, [0.0, 1.0, 2.0], "train", m)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        if m == "sla_violation_pct":
            ax.axhline(5.0, color="red", linestyle="--", linewidth=1.2, label="5% limit")
            ax.legend()
    out = PLOTS_DIR / "comparison_bars.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_unseen_generalization(
    final_df: pd.DataFrame, seed_df: pd.DataFrame | None = None
) -> Path:
    """Plot 2x2 grouped bar chart comparing train vs unseen mode."""
    policies = ["Threshold", "DQN", "PPO"]
    metrics = [
        ("total_reward", "Total Reward"),
        ("avg_cost", "Avg Cost"),
        ("avg_latency", "Avg Latency (ms)"),
        ("sla_violation_pct", "SLA Violation (%)"),
    ]
    x = np.arange(len(policies), dtype=float)
    width = 0.35
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for ax, (m, title) in zip(axes.flat, metrics):
        for idx, mode in enumerate(["train", "unseen"]):
            sub = final_df[(final_df["mode"] == mode) & (final_df["metric"] == m)]
            means = [float(sub[sub["policy"] == p]["mean"].iloc[0]) for p in policies]
            stds = [float(sub[sub["policy"] == p]["std"].iloc[0]) for p in policies]
            yerr = _clipped_yerr(means, stds, clip_zero=(m == "sla_violation_pct"))
            offset = -width / 2 if idx == 0 else width / 2
            ax.bar(x + offset, means, width, yerr=yerr, capsize=3, label=mode.capitalize())
            _overlay_seed_dots(ax, seed_df, policies, (x + offset).tolist(), mode, m)
        ax.set_xticks(x)
        ax.set_xticklabels(policies)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        if m == "sla_violation_pct":
            ax.axhline(5.0, color="red", linestyle="--", linewidth=1.2, label="5% limit")
    handles, labels = axes[1, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.99))
    out = PLOTS_DIR / "unseen_generalization.png"
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_spike_adaptation(
    config: dict[str, Any], start_offset: int = 20, window: int = 150
) -> Path:
    """Plot 3 stacked panels after warm-up: load, vm_count, and latency."""
    df = pd.read_csv(LOGS_DIR / "adaptation.csv")
    df = df[(df["step"] >= start_offset) & (df["step"] < start_offset + window)]
    sla_thr = float(config["env"]["sla_latency_threshold"])
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    first_pol = df["policy"].unique()[0]
    load_df = df[df["policy"] == first_pol]
    axes[0].plot(load_df["step"], load_df["load"], color="black", linewidth=1.5)
    axes[0].set_ylabel("Load")
    axes[0].set_title(f"Spike Adaptation (Steps {start_offset}–{start_offset + window})")
    for pol in df["policy"].unique():
        sub = df[df["policy"] == pol]
        c = COLORS.get(pol, None)
        axes[1].plot(sub["step"], sub["vm_count"], label=pol, color=c, linewidth=1.5)
        axes[2].plot(sub["step"], sub["latency"], label=pol, color=c, linewidth=1.5)
    axes[1].set_ylabel("VM Count")
    axes[1].legend(fontsize=8)
    axes[2].axhline(sla_thr, color="red", linestyle="--", linewidth=1.2, label="SLA limit")
    axes[2].set_ylabel("Latency (ms)")
    axes[2].set_xlabel("Step")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    out = PLOTS_DIR / "spike_adaptation.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_pareto(config: dict[str, Any], final_df: pd.DataFrame) -> Path:
    """Scatter plot of avg cost vs SLA % per model seed, with baseline as a star."""
    eval_seeds = [int(s) for s in config["train"]["eval_seeds"]]
    train_seeds = [int(s) for s in config["train"]["train_seeds"]]
    env_factory = lambda mode: AutoscaleEnv(config=config, mode=mode)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, algo_cls, prefix in [("DQN", DQN, "dqn"), ("PPO", PPO, "ppo")]:
        xs, ys = [], []
        for s in train_seeds:
            p = Path("results/models") / f"{prefix}_seed{s}.zip"
            if not p.exists():
                continue
            df = evaluate_policy(env_factory, algo_cls.load(p, device="cpu"), eval_seeds, "train")
            m = df[df["seed"] == "mean"].iloc[0]
            xs.append(float(m["avg_cost"]))
            ys.append(float(m["sla_violation_pct"]))
        ax.scatter(xs, ys, label=name, color=COLORS[name], s=60, alpha=0.85)
    b = final_df[(final_df["mode"] == "train") & (final_df["policy"] == "Threshold")]
    bx = float(b[b["metric"] == "avg_cost"]["mean"].iloc[0])
    by = float(b[b["metric"] == "sla_violation_pct"]["mean"].iloc[0])
    ax.scatter([bx], [by], marker="*", s=200, color=COLORS["Threshold"], label="Threshold")
    ax.axhline(5.0, color="red", linestyle="--", linewidth=1.2, label="5% SLA limit")
    ax.set_xlabel("Avg Cost")
    ax.set_ylabel("SLA Violation (%)")
    ax.set_title("Pareto: Avg Cost vs SLA Violation (Train Mode)")
    ax.legend()
    ax.grid(alpha=0.3)
    out = PLOTS_DIR / "pareto_cost_vs_sla.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_safety_ablation(
    final_df: pd.DataFrame, seed_df: pd.DataFrame | None = None
) -> Path | None:
    """Plot with vs without safety penalty for SLA % and cost if ablation exists."""
    if not final_df["policy"].str.contains("no safety").any():
        return None
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    algos = ["DQN", "PPO"]
    x = np.arange(len(algos), dtype=float)
    width = 0.35
    for ax, (metric, title) in zip(axes, [("sla_violation_pct", "SLA Violation (%)"), ("avg_cost", "Avg Cost")]):
        w_means = [float(final_df[(final_df["mode"] == "train") & (final_df["policy"] == a) & (final_df["metric"] == metric)]["mean"].iloc[0]) for a in algos]
        w_stds = [float(final_df[(final_df["mode"] == "train") & (final_df["policy"] == a) & (final_df["metric"] == metric)]["std"].iloc[0]) for a in algos]
        wo_means = [float(final_df[(final_df["mode"] == "train") & (final_df["policy"] == f"{a} (no safety)") & (final_df["metric"] == metric)]["mean"].iloc[0]) for a in algos]
        wo_stds = [float(final_df[(final_df["mode"] == "train") & (final_df["policy"] == f"{a} (no safety)") & (final_df["metric"] == metric)]["std"].iloc[0]) for a in algos]
        ax.bar(x - width / 2, w_means, width, yerr=_clipped_yerr(w_means, w_stds, metric == "sla_violation_pct"), capsize=3, label="With safety")
        ax.bar(x + width / 2, wo_means, width, yerr=_clipped_yerr(wo_means, wo_stds, metric == "sla_violation_pct"), capsize=3, label="No safety")
        _overlay_seed_dots(ax, seed_df, algos, (x - width / 2).tolist(), "train", metric)
        _overlay_seed_dots(ax, seed_df, [f"{a} (no safety)" for a in algos], (x + width / 2).tolist(), "train", metric)
        ax.set_xticks(x)
        ax.set_xticklabels(algos)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        if metric == "sla_violation_pct":
            ax.axhline(5.0, color="red", linestyle="--", linewidth=1.2, label="5% limit")
        ax.legend(fontsize=8)
    out = PLOTS_DIR / "safety_ablation.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def generate_all_plots(config_path: str = "configs/config.yaml") -> list[Path]:
    """Generate all evaluation plots and return their paths."""
    _set_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)
    final_df = pd.read_csv(LOGS_DIR / "final_results.csv")
    seed_path = LOGS_DIR / "final_results_per_seed.csv"
    seed_df = pd.read_csv(seed_path) if seed_path.exists() else None
    paths = [
        plot_learning_curves(final_df),
        plot_comparison_bars(final_df, seed_df),
        plot_unseen_generalization(final_df, seed_df),
        plot_spike_adaptation(config),
        plot_pareto(config, final_df),
    ]
    ablation = plot_safety_ablation(final_df, seed_df)
    if ablation is not None:
        paths.append(ablation)
    return paths


if __name__ == "__main__":
    generate_all_plots()
