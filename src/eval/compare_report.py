"""Report helpers for the tuned-baseline comparison."""

import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.baselines.threshold_autoscaler import ThresholdAutoscaler
from src.env.autoscale_env import AutoscaleEnv
from src.eval.full_eval import METRICS
from src.eval.rollout import evaluate_policy

LOG_DIR = Path("results/logs")
EVAL_SEEDS = [100, 101, 102, 103, 104]
MODES = ("train", "unseen")
REWARDS = ("default", "stable")


def reward_config(config: dict[str, Any], reward: str) -> dict[str, Any]:
    """Return a config copy with the reward weights for a table."""
    cfg = copy.deepcopy(config)
    if reward == "stable":
        cfg["reward"]["w_scale"] = float(cfg["stable"]["w_scale"])
    return cfg


def _fmt(row: dict[str, Any]) -> str:
    """Format one comparison row as a markdown table line."""
    return (
        f"| {row['policy']} ({row['variant']}) "
        f"| {row['total_reward_mean']:.2f} +/- {row['total_reward_std']:.2f} "
        f"| {row['reward_excl_scale_mean']:.2f} +/- {row['reward_excl_scale_std']:.2f} "
        f"| {row['avg_cost_mean']:.2f} +/- {row['avg_cost_std']:.2f} "
        f"| {row['avg_latency_mean']:.2f} +/- {row['avg_latency_std']:.2f} "
        f"| {row['sla_violation_pct_mean']:.2f} +/- {row['sla_violation_pct_std']:.2f} "
        f"| {row['scaling_actions_mean']:.1f} +/- {row['scaling_actions_std']:.1f} "
        f"| {row['scale_flips_mean']:.1f} +/- {row['scale_flips_std']:.1f} "
        f"| {row['constraint_satisfied']} |"
    )


def table_md(rows: list[dict[str, Any]], title: str) -> str:
    """Format one comparison table as markdown."""
    header = (
        f"## {title}\n\n"
        "| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) "
        "| SLA Violation (%) | Scaling Actions | Scale Flips | SLA < 5% |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
    )
    return header + "\n".join(_fmt(r) for r in rows) + "\n"


def conclusion(rows: list[dict[str, Any]], title: str) -> list[str]:
    """State which baselines beat the best RL agent on cost at SLA < 5%."""
    rl = [r for r in rows if r["variant"] == "rl" and r["constraint_satisfied"]]
    lines = [f"### {title}"]
    if not rl:
        lines.append("No RL row meets SLA < 5% in this table.")
        return lines
    best = min(rl, key=lambda r: r["avg_cost_mean"])
    lines.append(
        f"Best RL agent on cost at SLA < 5%: {best['policy']} "
        f"({best['avg_cost_mean']:.2f})."
    )
    beats, misses, unsafe = [], [], []
    for r in rows:
        if r["variant"] == "rl":
            continue
        name = f"{r['policy']} ({r['variant']})"
        if not r["constraint_satisfied"]:
            unsafe.append(name)
        elif r["avg_cost_mean"] < best["avg_cost_mean"]:
            beats.append(f"{name} ({r['avg_cost_mean']:.2f})")
        else:
            misses.append(f"{name} ({r['avg_cost_mean']:.2f})")
    lines.append("Beat it on cost: " + (", ".join(beats) if beats else "none") + ".")
    lines.append("Do not beat it: " + (", ".join(misses) if misses else "none") + ".")
    lines.append(
        "Over SLA limit, not compared: " + (", ".join(unsafe) if unsafe else "none") + "."
    )
    return lines


def sanity_check(config: dict[str, Any]) -> None:
    """Check the old tuned threshold rows against earlier results."""
    default_old = pd.read_csv(LOG_DIR / "final_results.csv")
    stable_old = pd.read_csv(LOG_DIR / "stable_results.csv")
    checks = [
        ("train", "Threshold", "best_baseline.json", "default"),
        ("unseen", "Threshold (tuned on unseen)", "best_baseline_unseen.json", "default"),
        ("train", "Threshold (stable)", "best_baseline_stable.json", "stable"),
        ("unseen", "Threshold (stable)", "best_baseline_stable.json", "stable"),
    ]
    print("Sanity check (earlier tuned Threshold rows):")
    for mode, old_policy, fname, reward in checks:
        data = json.loads((LOG_DIR / fname).read_text(encoding="utf-8"))
        policy = ThresholdAutoscaler(
            up_thr=float(data["scale_up_threshold"]),
            down_thr=float(data["scale_down_threshold"]),
            cooldown=int(data["cooldown_steps"]),
        )
        old = stable_old if reward == "stable" else default_old
        cfg = reward_config(config, reward)
        env_factory = lambda m: AutoscaleEnv(config=cfg, mode=m)
        df = evaluate_policy(env_factory, policy, EVAL_SEEDS, mode=mode)
        mean_row = df[df["seed"] == "mean"].iloc[0]
        old_rows = old[(old["mode"] == mode) & (old["policy"] == old_policy)]
        mismatches = []
        for m in METRICS:
            old_val = float(old_rows[old_rows["metric"] == m]["mean"].iloc[0])
            new_val = float(mean_row[m])
            if abs(old_val - new_val) > 1e-6:
                mismatches.append(f"{m}: old={old_val:.6f} new={new_val:.6f}")
        status = "match" if not mismatches else "MISMATCH " + "; ".join(mismatches)
        print(f"  {mode}/{old_policy}: {status}")
    print(
        "  static: earlier static rows are trace-replay rows "
        "(frontend replay_modes.json), not workload episodes. "
        "No same-setting row exists to match."
    )
