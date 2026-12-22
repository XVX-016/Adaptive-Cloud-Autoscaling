"""Task 33: robust evaluation v2 with the fixed300k control and bootstrap CIs."""

import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.baselines.profile import load_profile  # noqa: E402
from src.baselines.registry import build_baseline  # noqa: E402
from src.env.autoscale_env import load_config  # noqa: E402
from src.eval.model_guard import load_timesteps  # noqa: E402
from src.eval.robust_eval import (  # noqa: E402
    EVAL_SEEDS,
    LABELS,
    MODES,
    NAMES,
    make_env_factory,
    params_for,
)
from src.eval.robust_report_v2 import (  # noqa: E402
    HELDOUT_MODES,
    METRICS,
    SLA_LIMIT,
    bootstrap_md,
    comparison_md,
    criteria_md,
    mean,
    std,
    table_md,
)
from src.eval.rollout import evaluate_policy  # noqa: E402
from src.eval.robust_words import plain_words  # noqa: E402

MODELS_DIR = ROOT / "results" / "models"
OUT_PATH = ROOT / "results" / "logs" / "robust_comparison_v2.md"
CSV_PATH = ROOT / "results" / "logs" / "robust_comparison_v2.csv"
PREFIX = "  "
RL_SOURCES = [
    ("PPO_stable", "existing_stable", "base", 90_000, "ppo_seed*_stable.zip"),
    ("PPO_fixed300k", "fixed300k", "base", 300_000, "ppo_seed*_fixed300k.zip"),
    ("PPO_rand_base", "robust", "base", 300_000, "ppo_seed*_rand_base.zip"),
    ("PPO_rand_no_time", "robust", "no_time", 300_000, "ppo_seed*_rand_no_time.zip"),
    ("PPO_rand_plus", "robust", "plus", 300_000, "ppo_seed*_rand_plus.zip"),
]


def inventory_md() -> str:
    """List every rand/fixed300k model with its timesteps and seed counts."""
    pattern = re.compile(r"^(dqn|ppo)_seed(\d+)_(rand_(?:base|no_time|plus)|fixed300k)\.zip$")
    found: dict[tuple[str, str], list[str]] = {}
    for path in sorted(MODELS_DIR.glob("*.zip")):
        match = pattern.match(path.name)
        if match and int(match.group(2)) in range(5):
            key = (match.group(1), match.group(3))
            found.setdefault(key, []).append(f"{path.name} ({load_timesteps(path)} steps)")
    lines = ["## Model inventory (rand and fixed300k)", ""]
    for (algo, variant), names in sorted(found.items()):
        lines.append(f"- {algo}_{variant}: {len(names)} models")
        lines += [f"{PREFIX}- {name}" for name in names]
    for variant in ("base", "no_time", "plus"):
        seeds = found.get(("ppo", f"rand_{variant}"), [])
        assert len(seeds) == 5, f"ppo rand_{variant} has {len(seeds)} seeds, expected 5"
    fixed = found.get(("ppo", "fixed300k"), [])
    assert len(fixed) == 5, f"ppo fixed300k has {len(fixed)} seeds, expected 5"
    lines += ["", "Confirmed: PPO has 5 seeds for each of rand_base, rand_no_time, "
              "rand_plus and fixed300k.", ""]
    return "\n".join(lines)


def per_seed_means(df: pd.DataFrame) -> list[dict[str, float]]:
    """Return one metric dict per evaluated seed (skips the mean/std rows)."""
    keep = pd.to_numeric(df["seed"], errors="coerce").notna()
    return [{m: float(row[m]) for m in METRICS} for _, row in df[keep].iterrows()]


def rl_records(config: dict[str, Any]) -> list[dict]:
    """Evaluate the five PPO rows over four workloads, keeping model seeds apart."""
    records: list[dict] = []
    for policy, source, variant, min_steps, pattern in RL_SOURCES:
        paths = [MODELS_DIR / pattern.replace("*", str(seed)) for seed in range(5)]
        paths = [p for p in paths if "nosafety" not in p.name]
        assert len(paths) == 5, f"{policy}: found {len(paths)} models, expected 5"
        for path in paths:
            steps = load_timesteps(path)
            assert steps >= min_steps, f"{path.name} has {steps} steps (< {min_steps})"
        models = [PPO.load(path, device="cpu") for path in paths]
        for mode in MODES:
            factory = make_env_factory(config, mode, variant)
            items = []
            for model in models:
                df = evaluate_policy(factory, model, EVAL_SEEDS, mode=mode)
                items.append({m: sum(r[m] for r in per_seed_means(df)) / len(EVAL_SEEDS)
                              for m in METRICS})
            records.append(
                {"policy": policy, "source": source, "kind": "rl", "mode": mode, "items": items}
            )
    return records


def baseline_records(config: dict[str, Any], profile: dict[str, Any]) -> list[dict]:
    """Evaluate tuned_train and tuned_randomized baselines on the held-out loads."""
    records: list[dict] = []
    for mode in HELDOUT_MODES:
        factory = make_env_factory(config, mode, "base")
        for name in NAMES:
            for source in ("tuned_train", "tuned_randomized"):
                policy = build_baseline(
                    name, params=params_for(name, source, mode), config=config, profile=profile
                )
                df = evaluate_policy(factory, policy, EVAL_SEEDS, mode=mode)
                records.append(
                    {
                        "policy": LABELS[name],
                        "source": source,
                        "kind": "baseline",
                        "mode": mode,
                        "items": per_seed_means(df),
                    }
                )
    return records


def write_csv(records: list[dict]) -> None:
    """Write one flat row per policy and workload, averaged over seeds."""
    rows = []
    for rec in records:
        row = {key: rec[key] for key in ("mode", "policy", "source", "kind")}
        row["n"] = len(rec["items"])
        for name in METRICS:
            row[f"{name}_mean"] = round(mean(rec, name), 6)
            row[f"{name}_std"] = round(std(rec, name), 6)
        row["seeds_under_sla"] = sum(
            1 for it in rec["items"] if it["sla_violation_pct"] < SLA_LIMIT
        )
        rows.append(row)
    pd.DataFrame(rows).to_csv(CSV_PATH, index=False)


def main() -> None:
    """Run the full v2 evaluation, write the CSV and markdown report, and print it."""
    from src.eval.seed_study import custom_study

    if custom_study("ppo"):
        return
    config = load_config(str(ROOT / "configs" / "config.yaml"))
    profile = load_profile(config, mode="train")
    records = rl_records(config) + baseline_records(config, profile)
    md = "\n".join(
        [
            "# Robust comparison v2 (Task 33)",
            "",
            "PPO rows use 5 model seeds, each evaluated on seeds 100-104; the "
            "table reports mean +/- std across the 5 model seeds. Baselines are "
            "deterministic and are scored on the 5 evaluation seeds.",
            "",
            inventory_md(),
            table_md(records, MODES),
            criteria_md(records),
            comparison_md(records, HELDOUT_MODES),
            bootstrap_md(records),
            plain_words(records),
        ]
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(md, encoding="utf-8")
    write_csv(records)
    print(md)
    print(f"Saved {OUT_PATH} and {CSV_PATH}")


if __name__ == "__main__":
    main()
