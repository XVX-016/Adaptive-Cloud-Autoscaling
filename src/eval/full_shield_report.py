"""Task 35f item 5: full shield evaluation table and Amendment 2 check."""

import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from src.agents.shield import ShieldedPolicy
from src.baselines.profile import load_profile
from src.baselines.registry import DEFAULTS, build_baseline
from src.baselines.static import StaticPolicy
from src.env.autoscale_env import load_config
from src.eval.robust_eval import EVAL_SEEDS, LABELS, NAMES, params_for
from src.eval.shield_rollout import (
    bare_choose,
    build_env,
    mean_metrics,
    policy_choose,
    run_episode,
    shield_choose,
)

MODES = [("train", "train"), ("unseen", "unseen"), ("shift_a", "heldout:shift_a"), ("shift_b", "heldout:shift_b")]
VARIANT = {"rand_base": "base", "rand_no_time": "no_time", "rand_plus": "plus"}
COST_LIMIT = {"shift_a": 10.91, "shift_b": 13.85}


def _aggregate(per_model: list[dict[str, float]]) -> dict[str, float]:
    keys = ("reward_excl_scale", "avg_cost", "sla_violation_pct", "scaling_actions", "scale_flips", "avg_vm_count")
    out = {}
    for k in keys:
        out[f"{k}_mean"] = float(np.mean([r[k] for r in per_model]))
        out[f"{k}_std"] = float(np.std([r[k] for r in per_model], ddof=0))
    out["seeds_under_sla"] = int(sum(1 for r in per_model if r["sla_violation_pct"] < 5.0))
    out["n"] = len(per_model)
    return out


def _ppo_rows(policy: str, pattern: str, variant: str, config: dict) -> dict[str, dict]:
    paths = sorted(Path("results/models").glob(pattern))
    models = [PPO.load(path, device="cpu") for path in paths]
    out = {}
    for label, mode in MODES:
        bare = []
        for model in models:
            rows = []
            for seed in EVAL_SEEDS:
                env = build_env(config, mode)
                rows.append(run_episode(env, bare_choose(model, variant), seed))
            bare.append(mean_metrics(rows))
        out[f"{policy}_bare|{label}"] = _aggregate(bare)
    return out, models


def _shielded_rows(policy: str, models: list, variant: str, config: dict, guard_sets: dict) -> dict[str, dict]:
    out = {}
    for gname, guards in guard_sets.items():
        for label, mode in MODES:
            per_model = []
            for model in models:
                shield = ShieldedPolicy(model, guards["up_guard"], guards["down_guard"], guards["queue_guard"])
                rows = []
                for seed in EVAL_SEEDS:
                    env = build_env(config, mode)
                    rows.append(run_episode(env, shield_choose(model, shield, variant), seed, reset=shield.reset))
                per_model.append(mean_metrics(rows))
            out[f"{policy}_shield_{gname}|{label}"] = _aggregate(per_model)
            out[f"{policy}_shield_{gname}|{label}"]["per_model"] = per_model
    return out


def _guard_only_rows(tuned: dict, group: str, gname: str, config: dict) -> dict[str, dict]:
    out = {}
    for fam, variant in VARIANT.items():
        guards = tuned[group][fam]["stage2"]["best"]
        for label, mode in MODES:
            shield = ShieldedPolicy(_NoOp(), guards["up_guard"], guards["down_guard"], guards["queue_guard"])
            rows = []
            for seed in EVAL_SEEDS:
                env = build_env(config, mode)
                rows.append(run_episode(env, shield_choose(_NoOp(), shield, variant), seed, reset=shield.reset))
            out[f"guard_only_{fam}_{gname}|{label}"] = _aggregate(rows)
    return out


class _NoOp:
    """Policy that always returns no-op (action 1)."""

    def predict(self, obs, deterministic=True):  # noqa: ANN001
        """Return action 1."""
        return np.array([1]), None


def _baseline_rows(config: dict, profile: dict) -> dict[str, dict]:
    out = {}
    for label, mode in MODES:
        candidates = []
        for name in NAMES:
            for source in ("tuned_train", "tuned_randomized", "oracle"):
                policy = build_baseline(name, params=params_for(name, source, mode), config=config, profile=profile)
                rows = []
                for seed in EVAL_SEEDS:
                    env = build_env(config, mode)
                    rows.append(run_episode(env, policy_choose(policy), seed))
                agg = _aggregate(rows)
                agg["label"] = f"{LABELS[name]} ({source})"
                candidates.append(agg)
        safe = [c for c in candidates if c["sla_violation_pct_mean"] < 5.0]
        best = max(safe or candidates, key=lambda c: c["reward_excl_scale_mean"])
        out[f"best_baseline|{label}"] = best
    return out


def _fixed_rows(config: dict) -> dict[str, dict]:
    out = {}
    for label, mode in MODES:
        best = None
        for n in range(1, 21):
            rows = []
            for seed in EVAL_SEEDS:
                env = build_env(config, mode)
                rows.append(run_episode(env, policy_choose(StaticPolicy(n_vms=n)), seed, static_vms=n))
            agg = _aggregate(rows)
            if agg["sla_violation_pct_mean"] < 5.0 and (best is None or agg["avg_cost_mean"] < best["avg_cost_mean"]):
                best = agg
                best["label"] = f"best fixed VMs (N={n})"
        out[f"best_fixed|{label}"] = best
    return out


def _fmt(agg: dict, key: str, dec: int = 2) -> str:
    return f"{agg[f'{key}_mean']:.{dec}f} +/- {agg[f'{key}_std']:.{dec}f}"


def _print_table(rows: dict, title: str) -> None:
    print(f"\n### {title}")
    print("| policy | reward_excl | cost | SLA % | actions | flips | avg VMs | seeds <5% |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for key, agg in rows.items():
        if agg is None:
            print(f"| {key} | none | | | | | | |")
            continue
        label = key.split("|")[0] if "|" in key else key
        if "label" in agg and key.startswith("best_"):
            label = agg["label"]
        print(
            f"| {label} | {_fmt(agg,'reward_excl_scale')} | {_fmt(agg,'avg_cost')} | "
            f"{_fmt(agg,'sla_violation_pct')} | {agg['scaling_actions_mean']:.1f} | "
            f"{agg['scale_flips_mean']:.1f} | {agg['avg_vm_count_mean']:.1f} | "
            f"{agg['seeds_under_sla']}/{agg['n']} |"
        )


def run_full_report() -> None:
    """Run the full table and the Amendment 2 criterion check."""
    config = load_config("configs/config.yaml")
    profile = load_profile(config, mode="train")
    tuned = json.loads(Path("results/logs/shield_tuned.json").read_text())

    rows: dict[str, dict] = {}
    for fam in VARIANT:
        guard_sets = {
            "randomized": tuned["families"][fam]["stage2"]["best"],
            "stress": tuned["families_stress"][fam]["stage2"]["best"],
        }
        ppo, models = _ppo_rows(f"PPO_{fam}", f"ppo_seed*_{fam}.zip", VARIANT[fam], config)
        rows.update(ppo)
        rows.update(_shielded_rows(f"PPO_{fam}", models, VARIANT[fam], config, guard_sets))

    for policy, pattern in (("PPO_fixed300k", "ppo_seed*_fixed300k.zip"), ("PPO_stable", "ppo_seed*_stable.zip")):
        guard_sets = {
            "randomized": tuned["families"]["rand_base"]["stage2"]["best"],
            "stress": tuned["families_stress"]["rand_base"]["stage2"]["best"],
        }
        ppo, models = _ppo_rows(policy, pattern, "base", config)
        rows.update(ppo)
        rows.update(_shielded_rows(policy, models, "base", config, guard_sets))

    rows.update(_guard_only_rows(tuned, "families", "randomized", config))
    rows.update(_guard_only_rows(tuned, "families_stress", "stress", config))
    rows.update(_baseline_rows(config, profile))
    rows.update(_fixed_rows(config))

    for label, _mode in MODES:
        subset = {k: v for k, v in rows.items() if k.endswith(f"|{label}")}
        _print_table(subset, label)

    print("\n### Amendment 2 criterion on shift_a and shift_b")
    print("Need: mean SLA < 5% for >=4/5 seeds on both shift configs, and cost < 10.91 / 13.85.")
    for fam in VARIANT:
        for gname in ("randomized", "stress"):
            a = rows[f"PPO_{fam}_shield_{gname}|shift_a"]
            b = rows[f"PPO_{fam}_shield_{gname}|shift_b"]
            ok = (
                a["seeds_under_sla"] >= 4
                and b["seeds_under_sla"] >= 4
                and a["avg_cost_mean"] < COST_LIMIT["shift_a"]
                and b["avg_cost_mean"] < COST_LIMIT["shift_b"]
            )
            print(
                f"  PPO_{fam} [{gname}]: shift_a seeds<5%={a['seeds_under_sla']}/5, "
                f"SLA={a['sla_violation_pct_mean']:.2f}%, cost={a['avg_cost_mean']:.2f}/10.91; "
                f"shift_b seeds<5%={b['seeds_under_sla']}/5, SLA={b['sla_violation_pct_mean']:.2f}%, "
                f"cost={b['avg_cost_mean']:.2f}/13.85 -> {'PASS' if ok else 'FAIL'}"
            )
