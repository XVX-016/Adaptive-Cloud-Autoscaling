"""Report helpers for the tuned-baseline comparison."""

import copy
from pathlib import Path
from typing import Any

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

