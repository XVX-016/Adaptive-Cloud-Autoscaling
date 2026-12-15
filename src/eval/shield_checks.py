"""Task 35f checks: log integrity, tuned guards, degenerate shield, stress."""

import copy
import glob
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from src.agents.shield import ShieldedPolicy, get_observation_variant
from src.agents.tune_shield import stress_corner_params
from src.baselines.profile import load_profile
from src.baselines.registry import DEFAULTS, build_baseline
from src.baselines.static import StaticPolicy
from src.env.autoscale_env import load_config
from src.eval.rollout import evaluate_policy
from src.eval.shield_rollout import (
    bare_choose,
    build_env,
    mean_metrics,
    policy_choose,
    run_episode,
    shield_choose,
)
from src.agents.randomized_env import RandomizedWorkloadEnv

EVAL_SEEDS = [100, 101, 102, 103, 104]
VARIANT = {"rand_base": "base", "rand_no_time": "no_time", "rand_plus": "plus"}
OLD_SLA = 0.05333333333333333


def dedup_logs(log_dir: str = "results/logs") -> None:
    """Keep the first entry per candidate key and report removals."""
    print(
        "  Deduplication rule: keep the first line for each key "
        "(candidate_index + three guards), drop later lines with the same key, "
        "then write the file back only if something was dropped."
    )
    print(
        "  Why duplicates can appear: tune_shield appends one line per candidate "
        "and resumes by skipping keys already in the log. A run that stops between "
        "evaluating a candidate and writing its line leaves no line, so the next "
        "run evaluates the candidate again, which is correct. A run that is killed "
        "while two copies of the job write the same log (same family and workload) "
        "appends the same key twice."
    )
    for path in sorted(glob.glob(f"{log_dir}/shield_tuning_*.jsonl")):
        lines = [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        seen: set[str] = set()
        kept: list[str] = []
        dropped = 0
        for line in lines:
            key = json.loads(line)["key"]
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            kept.append(line)
        if dropped:
            Path(path).write_text("\n".join(kept) + "\n", encoding="utf-8")
        print(
            f"  {Path(path).name}: lines_in={len(lines)}, kept={len(kept)}, "
            f"duplicates_dropped={dropped}"
        )


def report_log_integrity(log_dir: str = "results/logs") -> None:
    """Item 1: line, index and pre-fix counts for every tuning log."""
    print("\n=== 1. Tuning log integrity ===")
    dedup_logs(log_dir)
    total_old = 0
    for path in sorted(glob.glob(f"{log_dir}/shield_tuning_*.jsonl")):
        entries = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        old = [e for e in entries if abs(e["mean_sla"] - OLD_SLA) < 1e-12]
        total_old += len(old)
        stages = sorted({e.get("stage", "?") for e in entries})
        print(
            f"  {Path(path).name}: lines={len(entries)}, "
            f"unique_candidate_indices={len({e['candidate_index'] for e in entries})}, "
            f"stages={','.join(stages)}, pre_fix_entries={len(old)}"
        )
    print(
        f"  Entries with the pre-fix mean_sla={OLD_SLA:.4f}: {total_old}."
    )
    print(
        "  Pre-fix test used: mean_sla equal to the old constant 0.05333333333333333, "
        "which the old averaging produced for every candidate because the seed row "
        "labelled 0.0 was averaged with the per-seed rows."
    )
    if total_old == 0:
        print(
            "  Nothing to delete and no candidate to re-run: every logged entry "
            "was produced after the SLA-averaging fix."
        )


def _guard_flags(up: float, down: float, queue: float) -> list[str]:
    flags = []
    for name, value, low, high in (
        ("up", up, 0.1, 0.9),
        ("down", down, 0.1, 0.7),
        ("queue", queue, 0.1, 0.9),
    ):
        width = high - low
        if value - low <= 0.1 * width or high - value <= 0.1 * width:
            flags.append(name)
    return flags


def report_tuned(log_path: str = "results/logs/shield_tuned.json") -> None:
    """Item 2: print every chosen shield, its range position and branch."""
    print("\n=== 2. Tuned shields ===")
    print("  Sampling ranges: up_guard [0.1, 0.9], down_guard [0.1, 0.7], queue_guard [0.1, 0.9]")
    data = json.loads(Path(log_path).read_text())
    for group, label in (("families", "randomized"), ("families_stress", "stress")):
        print(f"\n  -- {label} --")
        for fam, entry in data[group].items():
            best = entry["stage2"]["best"]
            up, down, queue = best["up_guard"], best["down_guard"], best["queue_guard"]
            stage1 = next(
                (c for c in entry["stage1"]["top_candidates"] if c["key"] == best["key"]),
                None,
            )
            branch1 = "SLA < 5% met -> highest reward" if stage1 and stage1["mean_sla"] < 5 else "fallback -> lowest SLA"
            branch2 = "SLA < 5% met -> highest reward" if best["stage2_mean_sla"] < 5 else "fallback -> lowest SLA"
            flags = _guard_flags(up, down, queue)
            print(
                f"  {fam}: up={up} down={down} queue={queue} "
                f"within_10pct_of_edge={flags or 'none'}"
            )
            print(
                f"    stage1: reward={stage1['mean_reward']:.2f} SLA={stage1['mean_sla']:.4f}% ({branch1})"
            )
            print(
                f"    stage2: reward={best['stage2_mean_reward']:.2f} "
                f"SLA={best['stage2_mean_sla']:.4f}% ({branch2})"
            )


def report_degenerate(config: dict, tuned_path: str = "results/logs/shield_tuned.json") -> None:
    """Item 3: bare vs shielded PPO on the same 50 randomized episodes."""
    print("\n=== 3. Degenerate-guard test (50 randomized episodes per shield) ===")
    data = json.loads(Path(tuned_path).read_text())
    print(
        "  shield | mean_vms | cost | actions | SLA% | override_frac | scale_up_frac"
    )
    hints = []
    for fam in ("rand_base", "rand_no_time", "rand_plus"):
        models = [PPO.load(f"results/models/ppo_seed{m}_{fam}.zip", device="cpu") for m in range(5)]
        for group, label in (("families", "randomized"), ("families_stress", "stress")):
            guards = data[group][fam]["stage2"]["best"]
            shield = ShieldedPolicy(models[0], guards["up_guard"], guards["down_guard"], guards["queue_guard"])
            bare_rows: list[dict] = []
            shield_rows: list[dict] = []
            for ms, model in enumerate(models):
                shield.policy = model
                for ws in range(10):
                    env = RandomizedWorkloadEnv(config=config, seed=ws, mode="randomized")
                    env.base_seed, env.episode_index = ws, ms
                    bare_rows.append(run_episode(env, bare_choose(model, VARIANT[fam]), ws))
                    env = RandomizedWorkloadEnv(config=config, seed=ws, mode="randomized")
                    env.base_seed, env.episode_index = ws, ms
                    shield.reset()
                    shield_rows.append(
                        run_episode(env, shield_choose(model, shield, VARIANT[fam]), ws, reset=shield.reset)
                    )
            bare = mean_metrics(bare_rows)
            sh = mean_metrics(shield_rows)
            print(
                f"  {fam}_{label}: shield vms={sh['avg_vm_count']:.2f} cost={sh['avg_cost']:.2f} "
                f"actions={sh['scaling_actions']:.1f} SLA={sh['sla_violation_pct']:.3f}% "
                f"override={sh['override_frac']:.3f} scale_up={sh['scale_up_frac']:.3f} | "
                f"bare vms={bare['avg_vm_count']:.2f} cost={bare['avg_cost']:.2f} "
                f"actions={bare['scaling_actions']:.1f} SLA={bare['sla_violation_pct']:.3f}%"
            )
            if sh["scale_up_frac"] > 0.9:
                hints.append(f"{fam}_{label}")
    if hints:
        print(f"  Always-scale-up shields: {', '.join(hints)}.")
    else:
        print("  No shield is effectively always scale-up (scale-up fraction <= 0.9 on every shield).")


def report_stress(config: dict) -> None:
    """Item 4: feasibility of each of the 8 stress corners."""
    print("\n=== 4. Stress-corner feasibility ===")
    profile = load_profile(config, mode="train")
    for corner in range(8):
        ec = copy.deepcopy(config)
        ec["workload"] = {**config.get("workload", {}), **stress_corner_params(config, corner)}
        factory = lambda _m, c=ec: build_env(c, "train")
        feasible = []
        for n in range(1, 21):
            df = evaluate_policy(factory, StaticPolicy(n_vms=n), EVAL_SEEDS, mode="train")
            mean = df[df["seed"] == "mean"].iloc[0]
            if float(mean["sla_violation_pct"]) < 5.0:
                feasible.append((n, float(mean["avg_cost"]), float(mean["sla_violation_pct"])))
        if feasible:
            best_n = min(feasible, key=lambda x: x[1])
            fixed = f"N={best_n[0]} cost={best_n[1]:.2f} SLA={best_n[2]:.2f}%"
        else:
            fixed = "none"
        model = PPO.load("results/models/ppo_seed0_rand_base.zip", device="cpu")
        bare = mean_metrics(
            [run_episode(build_env(ec, "train"), bare_choose(model, "base"), s) for s in EVAL_SEEDS]
        )
        best_base = None
        for name in DEFAULTS:
            policy = build_baseline(name, config=ec, profile=profile)
            df = evaluate_policy(factory, policy, EVAL_SEEDS, mode="train")
            mean = df[df["seed"] == "mean"].iloc[0]
            sla = float(mean["sla_violation_pct"])
            if best_base is None or sla < best_base[1]:
                best_base = (name, sla)
        print(
            f"  corner {corner}: fixed_VMs {fixed} | bare_PPO SLA={bare['sla_violation_pct']:.2f}% "
            f"| best_baseline={best_base[0]} SLA={best_base[1]:.2f}%"
        )
