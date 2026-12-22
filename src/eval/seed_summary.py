"""Amendment 6 study design and paired bootstrap over training seeds."""

from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = {
    "standard": ["PPO", "PPO_stable", "PPO_nosafety"],
    **{algo.lower(): [f"{algo}_{v}" for v in
                      ("rand_base", "rand_no_time", "rand_plus", "fixed300k")]
       for algo in ("PPO", "DQN")},
}


METRICS = ["sla_violation_pct", "reward_excl_scale", "avg_cost"]
MODES = ["train", "unseen", "shift_a", "shift_b"]


def bootstrap(values: np.ndarray, indices: np.ndarray) -> str:
    """Show mean, population standard deviation and percentile CI for the mean."""
    lower, upper = np.percentile(values[indices].mean(axis=1), [2.5, 97.5], method="linear")
    return f"{values.mean():.2f} +/- {values.std(ddof=0):.2f} [{lower:.2f}, {upper:.2f}]"


def ten_seed_tables(logs: Path) -> list[str]:
    """Emit only complete, balanced cohorts. Reject malformed or duplicate cells."""
    frames = []
    for group, policies in GROUPS.items():
        path = logs / f"study_{group}_0_1_2_3_4_5_6_7_8_9.csv"
        if not path.exists():
            return []
        df = pd.read_csv(path, float_precision="round_trip")
        modes = MODES[:2] if group == "standard" else MODES
        expected = pd.MultiIndex.from_product([policies, modes, range(10)])
        actual = df.set_index(["policy", "mode", "model_seed"]).index
        if not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
            raise ValueError(f"Incomplete or duplicated model seeds in {path}")
        if not np.isfinite(df[METRICS].to_numpy()).all():
            raise ValueError(f"Missing measurements in {path}")
        frames.append(df.set_index(["policy", "mode", "model_seed"]).loc[expected].reset_index())
    data = pd.concat(frames, ignore_index=True)
    indices = np.random.default_rng(20261222).integers(0, 10, size=(10000, 10))
    lines = ["## Table 8: Ten training seeds", "",
             "Mean +/- population SD [95% bootstrap interval for the mean]. Each model "
             "contributes one average over evaluation seeds 100-104. Intervals use "
             "10,000 common resamples of training seeds 0-9. Lower SLA and cost are better. "
             "Higher reward is better.", ""]
    for mode in MODES:
        lines += [f"### {mode}", "",
                  "| Policy | Below 5% | SLA violations (%) | Reward excl. scale | Avg cost |",
                  "| --- | --- | --- | --- | --- |"]
        for policy, group in data[data["mode"] == mode].groupby("policy", sort=False):
            group = group.sort_values("model_seed")
            count = int((group.sla_violation_pct < 5).sum())
            cells = [bootstrap(group[m].to_numpy(), indices) for m in METRICS]
            lines.append(f"| {policy} | {count}/10 | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["*Sources: results/logs/study_{standard,ppo,dqn}_0_1_2_3_4_5_6_7_8_9.csv*", "",
              "## Appendix: Original five-seed results and supporting tables", "",
              "Codex inspected partial seed-10 logs before Revision 5.2, which preceded "
              "the completed tuning results and left selection and success criteria unchanged.", ""]
    return lines
