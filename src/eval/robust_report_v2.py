"""Tables, per-seed criteria, comparisons and bootstrap CIs for robust eval v2."""

import numpy as np

METRICS = [
    "reward_excl_scale",
    "avg_cost",
    "avg_latency",
    "sla_violation_pct",
    "scaling_actions",
]
PPO_ROWS = ["PPO_stable", "PPO_fixed300k", "PPO_rand_base", "PPO_rand_no_time", "PPO_rand_plus"]
ROBUST_VARIANTS = ["PPO_rand_base", "PPO_rand_no_time", "PPO_rand_plus"]
HELDOUT_MODES = ["unseen", "heldout:shift_a", "heldout:shift_b"]
SLA_LIMIT = 5.0
CRITERION_A_REWARD = -4057.60
CRITERION_B_REWARD = -2250.0
N_BOOT = 10_000


def mean(record: dict, metric: str) -> float:
    """Return the mean of one metric over the record's seeds."""
    return float(np.mean([item[metric] for item in record["items"]]))


def std(record: dict, metric: str) -> float:
    """Return the population std of one metric over the record's seeds."""
    return float(np.std([item[metric] for item in record["items"]], ddof=0))


def find(records: list[dict], policy: str, mode: str) -> dict:
    """Return the record for one policy and workload."""
    for rec in records:
        if rec["policy"] == policy and rec["mode"] == mode:
            return rec
    raise KeyError(f"No record for {policy} on {mode}")


def fmt(value: float, nd: int = 2) -> str:
    """Format one number."""
    return f"{value:.{nd}f}"


def table_md(records: list[dict], modes: list[str]) -> str:
    """Build the per-workload table for the five PPO rows."""
    lines: list[str] = []
    header = (
        "| Policy | Reward (excl. scale) | Avg Cost | SLA Violation (%) | "
        "Scaling Actions | Seeds with SLA < 5% |"
    )
    sep = "| --- | --- | --- | --- | --- | --- |"
    for mode in modes:
        lines += [f"## {mode}", "", header, sep]
        for policy in PPO_ROWS:
            rec = find(records, policy, mode)
            pass_n = sum(1 for it in rec["items"] if it["sla_violation_pct"] < SLA_LIMIT)
            lines.append(
                f"| {policy} | {fmt(mean(rec, 'reward_excl_scale'))} +/- "
                f"{fmt(std(rec, 'reward_excl_scale'))} | "
                f"{fmt(mean(rec, 'avg_cost'))} +/- {fmt(std(rec, 'avg_cost'))} | "
                f"{fmt(mean(rec, 'sla_violation_pct'))} +/- "
                f"{fmt(std(rec, 'sla_violation_pct'))} | "
                f"{fmt(mean(rec, 'scaling_actions'), 1)} +/- "
                f"{fmt(std(rec, 'scaling_actions'), 1)} | {pass_n} of {len(rec['items'])} |"
            )
        lines.append("")
    return "\n".join(lines)


def criteria_md(records: list[dict]) -> str:
    """Print mean, std, per-seed values and pass counts for (a) and (b)."""
    lines = [
        "## Criteria (a) and (b) per PPO row",
        "",
        f"(a) unseen SLA < {SLA_LIMIT}% and unseen reward_excl_scale >= "
        f"{CRITERION_A_REWARD:.2f}. (b) train reward_excl_scale >= "
        f"{CRITERION_B_REWARD:.2f}.",
        "",
    ]
    for policy in PPO_ROWS:
        unseen = find(records, policy, "unseen")
        train = find(records, policy, "train")
        a_seeds = [
            it["sla_violation_pct"] < SLA_LIMIT and it["reward_excl_scale"] >= CRITERION_A_REWARD
            for it in unseen["items"]
        ]
        b_seeds = [it["reward_excl_scale"] >= CRITERION_B_REWARD for it in train["items"]]
        lines += [
            f"### {policy}",
            "",
            f"- unseen reward: mean {fmt(mean(unseen, 'reward_excl_scale'))}, std "
            f"{fmt(std(unseen, 'reward_excl_scale'))}; per seed "
            + ", ".join(fmt(it["reward_excl_scale"]) for it in unseen["items"]),
            f"- unseen SLA %: mean {fmt(mean(unseen, 'sla_violation_pct'))}, std "
            f"{fmt(std(unseen, 'sla_violation_pct'))}; per seed "
            + ", ".join(fmt(it["sla_violation_pct"]) for it in unseen["items"]),
            f"- (a): mean {'PASS' if mean(unseen, 'sla_violation_pct') < SLA_LIMIT and mean(unseen, 'reward_excl_scale') >= CRITERION_A_REWARD else 'FAIL'}; "
            f"seeds passing {sum(a_seeds)} of {len(a_seeds)}",
            f"- train reward: mean {fmt(mean(train, 'reward_excl_scale'))}, std "
            f"{fmt(std(train, 'reward_excl_scale'))}; per seed "
            + ", ".join(fmt(it["reward_excl_scale"]) for it in train["items"]),
            f"- (b): mean {'PASS' if mean(train, 'reward_excl_scale') >= CRITERION_B_REWARD else 'FAIL'}; "
            f"seeds passing {sum(b_seeds)} of {len(b_seeds)}",
            "",
        ]
    return "\n".join(lines)


def best_robust_policy(records: list[dict]) -> str:
    """Return the robust PPO variant with the best mean reward on held-out loads."""
    scores = {
        p: float(np.mean([mean(find(records, p, m), "reward_excl_scale") for m in HELDOUT_MODES]))
        for p in ROBUST_VARIANTS
    }
    return max(scores, key=scores.get)


def _gap_line(label: str, agent: dict, base: dict, metric: str, higher_better: bool) -> str:
    """Format one gap with both stds and a distinguishability verdict."""
    a_mean, b_mean = mean(agent, metric), mean(base, metric)
    gap = (a_mean - b_mean) if higher_better else (b_mean - a_mean)
    larger = max(std(agent, metric), std(base, metric))
    verdict = "not distinguishable" if abs(gap) < larger else "distinguishable"
    return (
        f"  - {label}: agent {fmt(a_mean)} +/- {fmt(std(agent, metric))} vs "
        f"{base['policy']} ({base['source']}) {fmt(b_mean)} +/- "
        f"{fmt(std(base, metric))}; gap {gap:+.2f}; larger std {fmt(larger)}; {verdict}"
    )


def comparison_md(records: list[dict], modes: list[str]) -> str:
    """Compare the best robust PPO variant with the best tuned baselines."""
    agent_policy = best_robust_policy(records)
    lines = [
        "## Best robust PPO variant vs best tuned baseline",
        "",
        f"Best robust PPO variant (highest mean reward over unseen, shift_a and "
        f"shift_b): {agent_policy}.",
        "",
        "Gap = agent minus baseline for reward, baseline minus agent for cost, so "
        "a positive gap favours the agent. 'not distinguishable' means |gap| is "
        "smaller than the larger of the two stds.",
        "",
    ]
    for mode in modes:
        lines.append(f"### {mode}")
        agent = find(records, agent_policy, mode)
        for source in ("tuned_randomized", "tuned_train"):
            pool = [
                r
                for r in records
                if r["mode"] == mode and r["source"] == source and r["kind"] == "baseline"
            ]
            safe = [r for r in pool if mean(r, "sla_violation_pct") < SLA_LIMIT]
            base = max(safe or pool, key=lambda r: mean(r, "reward_excl_scale"))
            note = "" if safe else " (no row below SLA 5%; best reward anyway)"
            lines.append(f"  baseline {base['policy']} tuned on {source}{note}")
            lines.append(_gap_line("reward", agent, base, "reward_excl_scale", True))
            lines.append(_gap_line("cost", agent, base, "avg_cost", False))
        lines.append("")
    return "\n".join(lines)


def bootstrap_diff(a: list[float], b: list[float], seed: int = 0) -> tuple[float, float, float]:
    """Return the 2.5/97.5 percentile 95% CI and the mean of a - b."""
    ra, rb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, ra.size, size=(N_BOOT, ra.size))
    ib = rng.integers(0, rb.size, size=(N_BOOT, rb.size))
    diffs = ra[ia].mean(axis=1) - rb[ib].mean(axis=1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float(diffs.mean())


def bootstrap_md(records: list[dict]) -> str:
    """Bootstrap the PPO_rand_plus vs PPO_fixed300k difference on unseen."""
    plus = find(records, "PPO_rand_plus", "unseen")
    fixed = find(records, "PPO_fixed300k", "unseen")
    lines = [
        "## 95% bootstrap CI for PPO_rand_plus minus PPO_fixed300k (unseen)",
        "",
        f"{N_BOOT} resamples over the 5 model seeds of each variant.",
        "",
    ]
    for metric, label in (("sla_violation_pct", "SLA %"), ("reward_excl_scale", "reward_excl_scale")):
        a = [it[metric] for it in plus["items"]]
        b = [it[metric] for it in fixed["items"]]
        low, high, mid = bootstrap_diff(a, b)
        verdict = "excludes 0" if low > 0 or high < 0 else "includes 0"
        lines.append(
            f"- {label}: difference {mid:+.2f}, 95% CI [{low:+.2f}, {high:+.2f}]; "
            f"the interval {verdict}."
        )
    lines.append("")
    return "\n".join(lines)
