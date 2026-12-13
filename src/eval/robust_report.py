"""Tables, criteria checks, and comparisons for the robust evaluation."""

from typing import Any

METRICS = [
    "reward_excl_scale",
    "avg_cost",
    "avg_latency",
    "sla_violation_pct",
    "scaling_actions",
    "scale_flips",
]
CRITERION_A_REWARD = -4057.60
CRITERION_B_REWARD = -2250.0


def table_md(rows: list[dict[str, Any]], workload: str) -> str:
    """Format one workload table as markdown."""
    sub = [r for r in rows if r["mode"] == workload]
    lines = [
        f"## {workload}",
        "",
        "| Policy | Source | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | "
        "SLA Violation (%) | Scaling Actions | Scale Flips | SLA < 5% |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in sub:
        lines.append(
            f"| {r['policy']} | {r['source']} "
            f"| {r['reward_excl_scale_mean']:.2f} +/- {r['reward_excl_scale_std']:.2f} "
            f"| {r['avg_cost_mean']:.2f} +/- {r['avg_cost_std']:.2f} "
            f"| {r['avg_latency_mean']:.2f} +/- {r['avg_latency_std']:.2f} "
            f"| {r['sla_violation_pct_mean']:.2f} +/- {r['sla_violation_pct_std']:.2f} "
            f"| {r['scaling_actions_mean']:.1f} +/- {r['scaling_actions_std']:.1f} "
            f"| {r['scale_flips_mean']:.1f} +/- {r['scale_flips_std']:.1f} "
            f"| {r['constraint_satisfied']} |"
        )
    return "\n".join(lines) + "\n"


def criteria_lines(rows: list[dict[str, Any]]) -> list[str]:
    """Check criteria (a)-(c) for every robust variant."""
    robust = [r for r in rows if r["source"] == "robust"]
    lines = ["## Pre-registered criteria"]
    if not robust:
        lines.append("NOT EVALUABLE: no robust models found (*_rand_*.zip).")
        return lines
    for label in sorted({r["policy"] for r in robust}):
        unseen = next(
            r for r in robust if r["policy"] == label and r["mode"] == "unseen"
        )
        train = next(r for r in robust if r["policy"] == label and r["mode"] == "train")
        a = unseen["constraint_satisfied"] and (
            unseen["reward_excl_scale_mean"] >= CRITERION_A_REWARD
        )
        b = train["reward_excl_scale_mean"] >= CRITERION_B_REWARD
        if a and b:
            outcome = "PASS (a) and (b); no negative result needed"
        else:
            outcome = "negative result under (c)"
        lines.append(
            f"- {label}: (a) {'PASS' if a else 'FAIL'} "
            f"[unseen SLA {unseen['sla_violation_pct_mean']:.2f}%, reward "
            f"{unseen['reward_excl_scale_mean']:.2f} vs required "
            f"{CRITERION_A_REWARD:.2f}]; "
            f"(b) {'PASS' if b else 'FAIL'} [train reward "
            f"{train['reward_excl_scale_mean']:.2f} vs required "
            f"{CRITERION_B_REWARD:.2f}] -> {outcome}"
        )
    return lines


def comparison_lines(rows: list[dict[str, Any]], workloads: list[str]) -> list[str]:
    """Compare the best robust agent with the best randomized-tuned baseline."""
    lines = ["## Best robust agent vs best baseline tuned on randomized_train"]
    robust = [r for r in rows if r["source"] == "robust"]
    if not robust:
        lines.append("No robust agent to compare.")
        return lines
    for workload in workloads:
        base_pool = [
            r
            for r in rows
            if r["mode"] == workload
            and r["source"] == "tuned_randomized"
            and r["constraint_satisfied"]
        ]
        if not base_pool:
            lines.append(f"- {workload}: no randomized-tuned baseline meets SLA < 5%.")
            continue
        base = max(base_pool, key=lambda r: r["reward_excl_scale_mean"])
        cands = [r for r in robust if r["mode"] == workload]
        agent = max(cands, key=lambda r: r["reward_excl_scale_mean"])
        reward_win = (
            "robust agent" if agent["reward_excl_scale_mean"] > base["reward_excl_scale_mean"]
            else f"baseline {base['policy']}"
        )
        cost_win = (
            "robust agent" if agent["avg_cost_mean"] < base["avg_cost_mean"]
            else f"baseline {base['policy']}"
        )
        lines.append(
            f"- {workload}: best robust {agent['policy']} "
            f"(reward {agent['reward_excl_scale_mean']:.2f}, "
            f"cost {agent['avg_cost_mean']:.2f}, SLA "
            f"{agent['sla_violation_pct_mean']:.2f}%) vs baseline {base['policy']} "
            f"(reward {base['reward_excl_scale_mean']:.2f}, "
            f"cost {base['avg_cost_mean']:.2f}, SLA "
            f"{base['sla_violation_pct_mean']:.2f}%); reward: {reward_win}; "
            f"cost: {cost_win}."
        )
    return lines
