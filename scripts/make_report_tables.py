"""Generate docs/report_tables.md from results/logs and replay export."""

import json
from pathlib import Path
import pandas as pd

from src.eval.seed_summary import ten_seed_tables

LOGS_DIR = Path("results/logs")
REPLAY_PATH = Path("frontend/public/data/replay_modes.json")
OUT_PATH = Path("docs/report_tables.md")


def _fmt_pm(mean: float, std: float, decimals: int = 2) -> str:
    """Format mean +/- std with fixed decimals."""
    return f"{mean:.{decimals}f} +/- {std:.{decimals}f}"


def _build_table1_baselines() -> list[str]:
    """Build Table 1 from baseline_comparison.csv (train/unseen, default reward)."""
    src = LOGS_DIR / "baseline_comparison.csv"
    df = pd.read_csv(src)
    lines = ["## Table 1: Baselines vs RL (Default Reward)", ""]
    for mode in ["train", "unseen"]:
        sub = df[(df["mode"] == mode) & (df["reward"] == "default")]
        lines.extend([
            f"### {mode.capitalize()} Mode",
            "",
            "| Policy | Variant | Model Seeds | Total Reward | Avg Cost | "
            "Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Safe |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ])
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['policy']} | {r['variant']} | {int(r['n'])} | "
                f"{_fmt_pm(r['total_reward_mean'], r['total_reward_std'])} | "
                f"{_fmt_pm(r['avg_cost_mean'], r['avg_cost_std'])} | "
                f"{_fmt_pm(r['avg_latency_mean'], r['avg_latency_std'])} | "
                f"{_fmt_pm(r['sla_violation_pct_mean'], r['sla_violation_pct_std'])} | "
                f"{_fmt_pm(r['scaling_actions_mean'], r['scaling_actions_std'])} | "
                f"{r['constraint_satisfied']} |"
            )
        lines.append("")
    lines.extend([f"*Source: `{src.as_posix()}`*", ""])
    return lines


def _build_table2_safety_ablation() -> list[str]:
    """Build Table 2 from final_results.csv and final_results_per_seed.csv."""
    src = LOGS_DIR / "final_results.csv"
    per_seed_src = LOGS_DIR / "final_results_per_seed.csv"
    df = pd.read_csv(src)
    ps = pd.read_csv(per_seed_src)
    seed_counts = ps.groupby(["mode", "policy"]).size().to_dict()
    under_5 = ps.assign(u5=ps["sla_violation_pct"] < 5.0).groupby(["mode", "policy"])["u5"].sum().to_dict()

    policies = ["Threshold", "DQN", "PPO", "DQN (no safety)", "PPO (no safety)"]
    lines = ["## Table 2: Safety Ablation", ""]
    for mode in ["train", "unseen"]:
        sub = df[(df["mode"] == mode) & (df["policy"].isin(policies))]
        lines.extend([
            f"### {mode.capitalize()} Mode",
            "",
            "| Policy | Model Seeds | Seeds < 5% SLA | Total Reward | Avg Cost | "
            "Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Safe |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ])
        for pol in policies:
            p_df = sub[sub["policy"] == pol].set_index("metric")
            if p_df.empty:
                continue
            n_seeds = int(seed_counts.get((mode, pol), 5))
            u5 = int(under_5.get((mode, pol), 5 if mode == "train" else 0))
            safe = bool(p_df.loc["total_reward", "constraint_satisfied"])
            lines.append(
                f"| {pol} | {n_seeds} | {u5}/{n_seeds} | "
                f"{_fmt_pm(p_df.loc['total_reward', 'mean'], p_df.loc['total_reward', 'std'])} | "
                f"{_fmt_pm(p_df.loc['avg_cost', 'mean'], p_df.loc['avg_cost', 'std'])} | "
                f"{_fmt_pm(p_df.loc['avg_latency', 'mean'], p_df.loc['avg_latency', 'std'])} | "
                f"{_fmt_pm(p_df.loc['sla_violation_pct', 'mean'], p_df.loc['sla_violation_pct', 'std'])} | "
                f"{_fmt_pm(p_df.loc['scaling_actions', 'mean'], p_df.loc['scaling_actions', 'std'])} | "
                f"{safe} |"
            )
        lines.append("")
    lines.extend([f"*Sources: `{src.as_posix()}`, `{per_seed_src.as_posix()}`*", ""])
    return lines


def _build_table3_stable() -> list[str]:
    """Build Table 3 (Stable Agents) from final_results.md (and final_results.csv if present)."""
    md_src = LOGS_DIR / "final_results.md"
    lines = ["## Table 3: Stable Agents (w_scale = 2.0)", ""]
    raw = md_src.read_text(encoding="utf-8").splitlines()
    section_map = {"## Stable (Train Mode)": "Train Mode", "## Stable (Unseen Mode)": "Unseen Mode"}
    cur_header = None
    for line in raw:
        if line in section_map:
            cur_header = section_map[line]
            lines.extend([
                f"### {cur_header}",
                "",
                "| Policy | Model Seeds | Total Reward | Reward (excl. scale) | "
                "Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scale Flips | Safe |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ])
        elif cur_header and line.startswith("| DQN_stable") or (cur_header and line.startswith("| PPO_stable")):
            parts = [p.strip() for p in line.strip("|").split("|")]
            # parts: Policy, Total Reward, Reward (excl. scale), Avg Cost, Avg Latency, SLA, Actions, Flips, Safe
            lines.append(
                f"| {parts[0]} | 5 | {parts[1]} | {parts[2]} | {parts[3]} | "
                f"{parts[4]} | {parts[5]} | {parts[7]} | {parts[8]} |"
            )
        elif cur_header and line.startswith("## "):
            cur_header = None
            lines.append("")
    lines.extend(["", f"*Source: `{md_src.as_posix()}`*", ""])
    return lines


def _build_table4_robust() -> list[str]:
    """Build Table 4 (Domain Randomization & Held-out Shifts) from robust_comparison_v2.csv."""
    src = LOGS_DIR / "robust_comparison_v2.csv"
    df = pd.read_csv(src)
    lines = ["## Table 4: Robustness & Domain Randomization", ""]
    for mode in ["train", "unseen", "heldout:shift_a", "heldout:shift_b"]:
        sub = df[df["mode"] == mode]
        lines.extend([
            f"### {mode}",
            "",
            "| Policy | Source | Model Seeds | Reward (excl. scale) | "
            "Avg Cost | SLA Violation (%) | Scaling Actions | Seeds < 5% SLA |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ])
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['policy']} | {r['source']} | {int(r['n'])} | "
                f"{_fmt_pm(r['reward_excl_scale_mean'], r['reward_excl_scale_std'])} | "
                f"{_fmt_pm(r['avg_cost_mean'], r['avg_cost_std'])} | "
                f"{_fmt_pm(r['sla_violation_pct_mean'], r['sla_violation_pct_std'])} | "
                f"{_fmt_pm(r['scaling_actions_mean'], r['scaling_actions_std'])} | "
                f"{int(r['seeds_under_sla'])}/{int(r['n'])} |"
            )
        lines.append("")
    lines.extend([f"*Source: `{src.as_posix()}`*", ""])
    return lines


def _build_shield_table() -> list[str]:
    """Build Shield and Guard-Only table from shield_comparison.csv."""
    src = LOGS_DIR / "shield_comparison.csv"
    df = pd.read_csv(src)
    sub = df[df["mode_type"].isin(["bare", "shielded", "guard_only"])]
    lines = [
        "## Shield & Guard-Only Comparison",
        "",
        "| Workload | Policy | Mode Type | Model Seeds | Reward (excl. scale) | "
        "Avg VMs | SLA Violation (%) | Actions | Flips | Seeds < 5% | Override Frac |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in sub.iterrows():
        n_seeds = 5 if r["mode_type"] in ("bare", "shielded") else 1
        lines.append(
            f"| {r['workload']} | {r['policy']} | {r['mode_type']} | {n_seeds} | "
            f"{r['reward_excl_scale']:.2f} | {r['avg_vms']:.2f} | "
            f"{r['sla_pct']:.2f} | {r['actions']:.2f} | {r['flips']:.2f} | "
            f"{int(r['seeds_under_5'])}/5 | {r['override_frac']:.4f} |"
        )
    lines.extend(["", f"*Source: `{src.as_posix()}`*", ""])
    return lines


def _build_table5_replay() -> list[str]:
    """Build Table 5 (Trace Replay) from replay_modes.json."""
    data = json.loads(REPLAY_PATH.read_text(encoding="utf-8"))
    lines = ["## Table 5: Real-World Trace Replay (NASA / Azure, excl. warmup)", ""]
    policies = ["threshold", "dqn_stable", "ppo_stable"]
    for trace_name, trace_data in data["traces"].items():
        lines.extend([
            f"### {trace_name}",
            "",
            "| Scale Mode | Policy | Avg VMs | SLA Violation (%) | Reward (excl. scale) | Scaling Actions |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        for scale_mode in data["scale_modes"]:
            mode_data = trace_data["modes"][scale_mode]
            for pol in policies:
                m = mode_data[pol]["excl_warmup"]
                lines.append(
                    f"| {scale_mode} | {pol} | {m['avg_vms']:.2f} | "
                    f"{m['sla_violation_pct']:.2f} | {m['reward_excl_scale']:.2f} | "
                    f"{int(m['scaling_actions'])} |"
                )
        lines.append("")
    lines.extend([f"*Source: `{REPLAY_PATH.as_posix()}`*", ""])
    return lines


def _build_table6_lagrangian() -> list[str]:
    """Build Table 6 (Lagrangian PPO vs PPO_rand_plus and PPO_fixed300k)."""
    lag_src = LOGS_DIR / "lagrangian_comparison.csv"
    rob_src = LOGS_DIR / "robust_comparison_v2.csv"
    lines = ["## Table 6: Lagrangian PPO vs Penalty-Based PPO", ""]
    if not lag_src.exists():
        lines.extend([
            f"*Pending: `{lag_src.as_posix()}` not yet generated (run training and `python -m src.eval.lagrangian_eval`).*",
            "",
        ])
        return lines

    lines.extend([
        "Revision 5.2 followed partial seed-10 training. Codex inspected the partial "
        "training and multiplier logs before the revision, and first inspected the "
        "completed tuning results after it. The tuning evaluation used seeds 13–29.",
        "",
    ])
    lag_df = pd.read_csv(lag_src)
    rob_df = pd.read_csv(rob_src)
    rows = []
    for mode, group in lag_df.groupby("mode"):
        group = group.sort_values("model_seed")
        if group.model_seed.tolist() != list(range(5)):
            raise ValueError(f"Incomplete Lagrangian group: {mode}")
        row = dict(mode=mode, policy="PPO_lagrangian", n=5,
                   seeds_under_sla=int((group.sla_violation_pct < 5).sum()),
                   lambdas=", ".join(f"s{r.model_seed}={r.final_lambda:.6f}" for r in group.itertuples()))
        for metric in ("reward_excl_scale", "avg_cost", "sla_violation_pct"):
            row[metric + "_mean"] = group[metric].mean()
            row[metric + "_std"] = group[metric].std(ddof=0)
        rows.append(row)
    controls = rob_df[rob_df.policy.isin(["PPO_rand_plus", "PPO_fixed300k"])]
    return lines + _comparison_rows(pd.concat([controls, pd.DataFrame(rows)]), lag_src, True)


def _comparison_rows(df: pd.DataFrame, source: Path, show_lambda: bool) -> list[str]:
    """Use common metrics, population deviations and the v2 mode names."""
    headers = ["Mode", "Policy", "Seeds < 5% SLA", "Reward excl. scale", "Avg cost", "SLA violation (%)"]
    if show_lambda:
        headers.append("Final lambda by seed")
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    modes = df["mode"].str.replace("heldout:", "", regex=False)
    for mode in ["train", "unseen", "shift_a", "shift_b"]:
        group = df[modes == mode]
        if len(group) != (3 if show_lambda else 7) or group.policy.duplicated().any() or not group.n.eq(5).all():
            raise ValueError(f"Incomplete comparison for {mode}")
        for _, row in group.iterrows():
            cells = [mode, row["policy"], f"{int(row['seeds_under_sla'])}/{int(row['n'])}"]
            for metric in ("reward_excl_scale", "avg_cost", "sla_violation_pct"):
                cells.append(_fmt_pm(row[metric + "_mean"], row[metric + "_std"]))
            if show_lambda:
                cells.append(row["lambdas"] if pd.notna(row["lambdas"]) else "-")
            lines.append("| " + " | ".join(cells) + " |")
    return lines + ["", f"*Sources: `{source.name}`, `robust_comparison_v2.csv`*", ""]


def _build_table7_dqn_robust() -> list[str]:
    """Compare DQN variants and the fixed control with corresponding PPO runs."""
    src = LOGS_DIR / "robust_comparison_dqn.csv"
    lines = ["## Table 7: Randomised DQN, fixed-workload DQN and randomised PPO", ""]
    if not src.exists():
        return lines + ["*Pending five training seeds for each DQN variant and the fixed control.*", ""]
    dqn = pd.read_csv(src).rename(columns={"n_seeds": "n", "seeds_under_5": "seeds_under_sla"})
    ppo = pd.read_csv(LOGS_DIR / "robust_comparison_v2.csv")
    controls = ppo[ppo.policy.isin(["PPO_rand_base", "PPO_rand_no_time", "PPO_rand_plus"])]
    return lines + _comparison_rows(pd.concat([controls, dqn]), src, False)


def main() -> None:
    """Generate docs/report_tables.md from results/logs and replay_modes.json."""
    sections = [
        "# Report Tables (Generated from `results/logs/` and Replay Export)",
        "",
        *ten_seed_tables(LOGS_DIR),
        *_build_table1_baselines(),
        *_build_table2_safety_ablation(),
        *_build_table3_stable(),
        *_build_table4_robust(),
        *_build_shield_table(),
        *_build_table5_replay(),
        *_build_table6_lagrangian(),
        *_build_table7_dqn_robust(),
    ]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(sections), encoding="utf-8")


if __name__ == "__main__":
    main()
