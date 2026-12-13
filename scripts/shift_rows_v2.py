"""Task 34: shift_a and shift_b rows for the robust PPO agents and tuned baselines."""

import csv
import sys
from pathlib import Path

import pandas as pd
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.baselines.profile import load_profile  # noqa: E402
from src.baselines.registry import build_baseline  # noqa: E402
from src.env.autoscale_env import load_config  # noqa: E402
from src.eval.robust_eval import (  # noqa: E402
    EVAL_SEEDS,
    LABELS,
    NAMES,
    make_env_factory,
    params_for,
)
from src.eval.rollout import evaluate_policy  # noqa: E402

LOGS = ROOT / "results" / "logs"
CSV_PATH = LOGS / "robust_comparison_v2.csv"
OUT_PATH = LOGS / "shift_rows_v2.log"
MODES = ["heldout:shift_a", "heldout:shift_b"]
PPO_ROWS = ["PPO_rand_base", "PPO_rand_no_time", "PPO_rand_plus", "PPO_fixed300k"]
SOURCES = ["tuned_randomized", "tuned_train", "oracle"]
SLA_LIMIT = 5.0


def load_ppo_rows() -> dict[tuple[str, str], dict[str, str]]:
    """Read the PPO rows of the v2 CSV, keyed by (mode, policy)."""
    with CSV_PATH.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {(r["mode"], r["policy"]): r for r in rows if r["kind"] == "rl"}


def eval_baseline(config: dict[str, Any], profile: dict[str, Any], mode: str,
                  name: str, source: str) -> dict[str, float]:
    """Score one baseline on one workload and average over the evaluation seeds."""
    factory = make_env_factory(config, mode, "base")
    policy = build_baseline(
        name, params=params_for(name, source, mode), config=config, profile=profile
    )
    df = evaluate_policy(factory, policy, EVAL_SEEDS, mode=mode)
    per_seed = df[pd.to_numeric(df["seed"], errors="coerce").notna()]
    sla = per_seed["sla_violation_pct"].astype(float).to_numpy()
    return {
        "reward": float(per_seed["reward_excl_scale"].astype(float).mean()),
        "reward_std": float(per_seed["reward_excl_scale"].astype(float).std(ddof=0)),
        "cost": float(per_seed["avg_cost"].astype(float).mean()),
        "cost_std": float(per_seed["avg_cost"].astype(float).std(ddof=0)),
        "sla": float(sla.mean()),
        "sla_std": float(sla.std(ddof=0)),
        "under": int((sla < SLA_LIMIT).sum()),
        "n": int(sla.size),
    }


def best_of(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the highest-reward row, preferring rows that stay below the SLA limit."""
    safe = [r for r in rows if r["sla"] < SLA_LIMIT]
    return max(safe or rows, key=lambda r: r["reward"])


def main() -> None:
    """Print the shift_a and shift_b tables and save them to a log file."""
    config = load_config(str(ROOT / "configs" / "config.yaml"))
    profile = load_profile(config, mode="train")
    ppo = load_ppo_rows()
    lines: list[str] = ["# Shift rows (Task 34)", ""]
    for mode in MODES:
        baselines: list[dict[str, Any]] = []
        for name in NAMES:
            for source in SOURCES:
                stats = eval_baseline(config, profile, mode, name, source)
                baselines.append({"policy": LABELS[name], "source": source, **stats})
        lines += [f"## {mode}", "", "| Policy | SLA % | Avg cost | Seeds with SLA < 5% |",
                  "| --- | --- | --- | --- |"]
        for policy in PPO_ROWS:
            row = ppo[(mode, policy)]
            lines.append(
                f"| {policy} | {float(row['sla_violation_pct_mean']):.2f} +/- "
                f"{float(row['sla_violation_pct_std']):.2f} | "
                f"{float(row['avg_cost_mean']):.2f} +/- {float(row['avg_cost_std']):.2f} | "
                f"{row['seeds_under_sla']} of {row['n']} |"
            )
        lines.append("")
        for source in SOURCES:
            pool = [b for b in baselines if b["source"] == source]
            best = best_of(pool)
            tag = "ORACLE (tuned on this config)" if source == "oracle" else f"tuned on {source}"
            lines.append(
                f"- best baseline {tag}: {best['policy']}; reward "
                f"{best['reward']:.2f} +/- {best['reward_std']:.2f}, cost "
                f"{best['cost']:.2f} +/- {best['cost_std']:.2f}, SLA "
                f"{best['sla']:.2f} +/- {best['sla_std']:.2f}%, "
                f"{best['under']} of {best['n']} seeds under {SLA_LIMIT:.0f}%"
            )
        lines.append("")
    text = "\n".join(lines)
    OUT_PATH.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
