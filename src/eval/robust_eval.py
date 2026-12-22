"""Evaluate robust agents, stable agents, and tuned baselines on four workloads."""

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from stable_baselines3 import DQN, PPO

from src.agents.obs_variants import make_obs_variant
from src.agents.randomized_env import RandomizedWorkloadEnv
from src.baselines.profile import load_profile
from src.baselines.registry import build_baseline
from src.env.autoscale_env import AutoscaleEnv, load_config
from src.eval.model_guard import assert_full_models, load_timesteps
from src.eval.robust_report import METRICS, comparison_lines, criteria_lines, table_md
from src.eval.rollout import evaluate_policy

LOG_DIR = Path("results/logs")
MODELS_DIR = Path("results/models")
TUNED_DIR = LOG_DIR / "baselines_tuned"
EVAL_SEEDS = [100, 101, 102, 103, 104]
MODES = ["train", "unseen", "heldout:shift_a", "heldout:shift_b"]
NAMES = [
    "threshold",
    "hpa_style",
    "target_tracking",
    "step_scaling",
    "scheduled",
    "predictive",
    "static",
]
LABELS = {
    "threshold": "Threshold",
    "hpa_style": "HPA-style",
    "target_tracking": "Target-tracking",
    "step_scaling": "Step-scaling",
    "scheduled": "Scheduled",
    "predictive": "Predictive",
    "static": "Static",
}
ORACLE_KEYS = {
    "train": ("train", "default"),
    "unseen": ("unseen", "default"),
    "heldout:shift_a": ("heldout_shift_a", "stable"),
    "heldout:shift_b": ("heldout_shift_b", "stable"),
}
ROBUST_STEPS = 300_000


def make_env_factory(config: dict[str, Any], mode: str, variant: str):
    """Return a factory that builds the given workload with the variant obs."""

    def factory(_mode: str) -> Any:
        if mode.startswith("heldout:"):
            env: Any = RandomizedWorkloadEnv(config=config, seed=EVAL_SEEDS[0], mode=mode)
        else:
            env = AutoscaleEnv(config=config, mode=mode)
        return make_obs_variant(env, variant=variant)

    return factory


def _params(name: str, slug: str, reward: str) -> dict[str, Any]:
    """Load tuned parameters for one baseline and setting."""
    path = TUNED_DIR / f"{name}_{slug}_{reward}.json"
    return json.loads(path.read_text(encoding="utf-8"))["params"]


def params_for(name: str, source: str, workload: str) -> dict[str, Any]:
    """Load parameters for a baseline under one source label."""
    if source == "tuned_train":
        return _params(name, "train", "default")
    if source == "tuned_randomized":
        return _params(name, "randomized", "stable")
    slug, reward = ORACLE_KEYS[workload]
    return _params(name, slug, reward)


def closed_stats(df: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    """Return metric means and stds from evaluate_policy output."""
    mean_row = df[df["seed"] == "mean"].iloc[0]
    std_row = df[df["seed"] == "std"].iloc[0]
    means = {m: float(mean_row[m]) for m in METRICS}
    stds = {m: float(std_row[m]) for m in METRICS}
    return means, stds


def _row(
    workload: str,
    policy: str,
    source: str,
    kind: str,
    n: int,
    means: dict[str, float],
    stds: dict[str, float],
) -> dict[str, Any]:
    """Build one flat result row."""
    row: dict[str, Any] = {
        "mode": workload,
        "policy": policy,
        "source": source,
        "kind": kind,
        "n": n,
        "constraint_satisfied": bool(means["sla_violation_pct"] < 5.0),
    }
    for m in METRICS:
        row[f"{m}_mean"] = means[m]
        row[f"{m}_std"] = stds[m]
    return row


def baseline_rows(
    config: dict[str, Any], profile: dict[str, Any], name: str
) -> list[dict[str, Any]]:
    """Evaluate one baseline tuned on train, tuned on randomized_train, and oracle."""
    rows: list[dict[str, Any]] = []
    for workload in MODES:
        factory = make_env_factory(config, workload, "base")
        for source in ("tuned_train", "tuned_randomized", "oracle"):
            policy = build_baseline(
                name, params=params_for(name, source, workload), config=config,
                profile=profile,
            )
            df = evaluate_policy(factory, policy, EVAL_SEEDS, mode=workload)
            means, stds = closed_stats(df)
            rows.append(
                _row(workload, LABELS[name], source, "baseline", 1, means, stds)
            )
    return rows


def rl_group_rows(
    config: dict[str, Any],
    label: str,
    algo_cls: Any,
    paths: list[Path],
    variant: str,
    source: str,
    min_steps: int,
) -> list[dict[str, Any]]:
    """Evaluate a group of model seeds and average across model seeds."""
    assert_full_models(paths)
    for path in paths:
        steps = load_timesteps(path)
        assert steps >= min_steps, f"{path.name} has {steps} steps (< {min_steps})"
    rows: list[dict[str, Any]] = []
    for workload in MODES:
        factory = make_env_factory(config, workload, variant)
        per_model: list[dict[str, float]] = []
        for path in paths:
            model = algo_cls.load(path, device="cpu")
            df = evaluate_policy(factory, model, EVAL_SEEDS, mode=workload)
            per_model.append(closed_stats(df)[0])
        group = pd.DataFrame(per_model)
        means = {m: float(group[m].mean()) for m in METRICS}
        stds = {m: float(group[m].std(ddof=0)) for m in METRICS}
        rows.append(_row(workload, label, source, "rl", len(paths), means, stds))
    return rows


def robust_groups() -> dict[tuple[str, str], list[Path]]:
    """Find robust models and group them by algorithm and variant."""
    groups: dict[tuple[str, str], list[Path]] = {}
    pattern = re.compile(r"^(dqn|ppo)_seed(\d+)_rand_(base|no_time|plus)\.zip$")
    for path in sorted(MODELS_DIR.glob("*_rand_*.zip")):
        match = pattern.match(path.name)
        if match and int(match.group(2)) in range(5):
            groups.setdefault((match.group(1), match.group(3)), []).append(path)
    return groups


def collect_rows(config: dict[str, Any], profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Evaluate every requested group and return flat rows."""
    rows: list[dict[str, Any]] = []
    for name in NAMES:
        rows += baseline_rows(config, profile, name)
    for label, cls in (("DQN_stable", DQN), ("PPO_stable", PPO)):
        paths = [
            p
            for p in sorted(MODELS_DIR.glob(f"{label.split('_')[0].lower()}_seed*_stable.zip"))
            if re.fullmatch(r"(ppo|dqn)_seed[0-4]_stable.zip", p.name)
        ]
        if paths:
            rows += rl_group_rows(
                config, label, cls, paths, "base", "existing_stable", 90_000
            )
    for (algo, variant), paths in robust_groups().items():
        cls = DQN if algo == "dqn" else PPO
        rows += rl_group_rows(
            config, f"{algo.upper()}_rand_{variant}", cls, sorted(paths),
            variant, "robust", ROBUST_STEPS,
        )
    return rows


def main() -> None:
    """Run the evaluation, save CSV and Markdown, and print everything."""
    from src.eval.seed_study import custom_study

    if custom_study("ppo", "dqn"):
        return
    config = load_config("configs/config.yaml")
    profile = load_profile(config, mode="train")
    rows = collect_rows(config, profile)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(LOG_DIR / "robust_comparison.csv", index=False)

    md = (
        "# Robust Agent Evaluation\n\n"
        "PRELIMINARY: robust rows use 1 model seed (seed 0) per algorithm and "
        "variant. See docs/EXPERIMENT_PLAN.md, Amendment 1, for the "
        "randomized-tuned baselines.\n\n"
    )
    for workload in MODES:
        md += table_md(rows, workload) + "\n"
    md += "\n".join(criteria_lines(rows)) + "\n\n"
    md += "\n".join(comparison_lines(rows, MODES)) + "\n"
    (LOG_DIR / "robust_comparison.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved {LOG_DIR / 'robust_comparison.csv'} and .md")


if __name__ == "__main__":
    main()
