"""Full shield evaluation script (Task 35g).

Evaluates bare/shielded PPO families, controls, guard-only, baselines, and
best fixed VM counts on seeds 100-104 across train, unseen, shift_a, shift_b.
"""

import argparse
import copy
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)
from stable_baselines3 import PPO

from src.baselines.profile import load_profile
from src.baselines.registry import DEFAULTS, build_baseline
from src.baselines.static import StaticPolicy
from src.agents.obs_variants import make_obs_variant
from src.agents.shield import ShieldedPolicy
from src.env.autoscale_env import load_config
from src.eval.robust_eval import params_for
from src.eval.shield_rollout import build_env

EVAL_SEEDS = [100, 101, 102, 103, 104]
WORKLOADS = ["train", "unseen", "shift_a", "shift_b"]
FIXED_VM_BAR = {"shift_a": 10.91, "shift_b": 13.85}


def mean_excluding_summary(df, col):
    """Mean of *col* over per-seed rows only (excludes 'mean'/'std' rows)."""
    if df is None or (hasattr(df, "empty") and df.empty) or col not in getattr(df, "columns", []):
        return None
    if "seed" in df.columns:
        df = df[~df["seed"].isin(["mean", "std"])]
    if df.empty:
        return None
    return float(df[col].mean())


def load_tuned_guards(tuned_path: str = "results/logs/shield_tuned.json") -> dict:
    """Load tuned guards from JSON file."""
    if not os.path.exists(tuned_path):
        raise FileNotFoundError(
            f"Tuned guards not found at {tuned_path}. Run tune_shield.py first."
        )
    with open(tuned_path, "r", encoding="utf-8") as f:
        return json.load(f)


class _NoOpModel:
    """Dummy model that always proposes action 1 (no-op) for guard-only runs."""

    def predict(self, obs, deterministic=True):
        return 1, None


def _run_episode(env, choose_fn, seed: int) -> dict:
    """Run one episode and return per-episode metrics + override breakdown."""
    obs, _ = env.reset(seed=seed)
    done = False
    rew_excl = 0.0
    costs, slas = [], []
    actions, flips, prev_dir = 0, 0, 0
    steps = 0
    forced_up, blocked_down = 0, 0
    while not done:
        act, ov_type = choose_fn(obs)
        obs, _r, term, trunc, info = env.step(int(act))
        done = bool(term or trunc)
        steps += 1
        rew_excl += float(info.get("reward_excl_scale", 0.0))
        costs.append(float(info.get("vm_count", info.get("cost", 0.0))))
        slas.append(int(info.get("sla_violation", 0)))
        if act != 1:
            actions += 1
            d = 1 if act == 2 else -1
            if prev_dir != 0 and d != prev_dir:
                flips += 1
            prev_dir = d
        if ov_type == "forced_up":
            forced_up += 1
        elif ov_type == "blocked_down":
            blocked_down += 1
    return {
        "reward_excl_scale": rew_excl,
        "avg_vms": float(np.mean(costs)) if costs else 0.0,
        "sla_pct": float(100.0 * np.mean(slas)) if slas else 0.0,
        "actions": float(actions),
        "flips": float(flips),
        "override_frac": (forced_up + blocked_down) / max(1, steps),
        "forced_up_frac": forced_up / max(1, steps),
        "blocked_down_frac": blocked_down / max(1, steps),
    }


def _agg_episodes(eps: list[dict]) -> dict:
    """Aggregate per-episode dicts into mean metrics + seeds_under_5."""
    return {
        "reward_excl_scale": float(np.mean([e["reward_excl_scale"] for e in eps])),
        "avg_vms": float(np.mean([e["avg_vms"] for e in eps])),
        "sla_pct": float(np.mean([e["sla_pct"] for e in eps])),
        "actions": float(np.mean([e["actions"] for e in eps])),
        "flips": float(np.mean([e["flips"] for e in eps])),
        "seeds_under_5": int(sum(1 for e in eps if e["sla_pct"] < 5.0)),
        "override_frac": float(np.mean([e["override_frac"] for e in eps])),
        "forced_up_frac": float(np.mean([e["forced_up_frac"] for e in eps])),
        "blocked_down_frac": float(np.mean([e["blocked_down_frac"] for e in eps])),
    }


def _shield_chooser(model, guards: dict | None):
    """Return a choose_fn(obs) -> (action, override_type).

    Expects *obs* to already be in the policy's observation variant
    (via ObsVariantWrapper), where indices 0, 1, 2 are always
    cpu_util, queue, and vm_count.
    """
    if guards is None:
        def _bare(obs):
            act, _ = model.predict(obs, deterministic=True)
            return int(act), "none"
        return _bare

    class _Passthrough:
        def __init__(self):
            self.act = 1

        def predict(self, _obs, deterministic=True):
            return self.act, None

    passthrough = _Passthrough()
    shield = ShieldedPolicy(
        passthrough, guards["up_guard"], guards["down_guard"], guards["queue_guard"]
    )
    assert shield.up_guard == guards["up_guard"]
    assert shield.down_guard == guards["down_guard"]
    assert shield.queue_guard == guards["queue_guard"]

    def _shielded(obs):
        raw_act, _ = model.predict(obs, deterministic=True)
        passthrough.act = int(raw_act)
        final_act = int(shield.predict(obs, deterministic=True, variant="base"))
        if final_act != int(raw_act):
            ov = "forced_up" if final_act == 2 else "blocked_down"
        else:
            ov = "none"
        return final_act, ov

    return _shielded


def _eval_models(models: list, guards: dict | None, variant: str, config: dict, mode: str) -> dict:
    """Evaluate a list of PPO models on EVAL_SEEDS; return aggregated metrics."""
    per_model_sla = []
    all_eps = []
    chooser_list = [_shield_chooser(m, guards) for m in models]
    for chooser in chooser_list:
        m_eps = [
            _run_episode(make_obs_variant(build_env(config, mode, s), variant=variant), chooser, s)
            for s in EVAL_SEEDS
        ]
        all_eps.extend(m_eps)
        per_model_sla.append(float(np.mean([e["sla_pct"] for e in m_eps])))
    agg = _agg_episodes(all_eps)
    agg["seeds_under_5"] = int(sum(1 for s in per_model_sla if s < 5.0))
    return agg


def _best_fixed_vm(config: dict, mode: str) -> dict:
    """Find best fixed VM count (lowest cost with SLA < 5%) on mode."""
    best = None
    for n in range(1, 21):
        pol = StaticPolicy(n_vms=n)
        eps = [_run_episode(build_env(config, mode, s), lambda o, p=pol: (int(p.predict(o)[0]), "none"), s) for s in EVAL_SEEDS]
        agg = _agg_episodes(eps)
        if agg["sla_pct"] < 5.0 and (best is None or agg["avg_vms"] < best["avg_vms"]):
            best = {**agg, "n_vms": n}
    return best or {**_agg_episodes(eps), "n_vms": 20}


def main():
    parser = argparse.ArgumentParser(description="Full shield evaluation")
    parser.add_argument("--smoke", action="store_true", help="1 model seed, eval seeds 100-101, temp output dir")
    args = parser.parse_args()

    eval_seeds = [100, 101] if args.smoke else EVAL_SEEDS
    model_seeds = [0] if args.smoke else list(range(5))
    out_dir = tempfile.mkdtemp() if args.smoke else "results/logs"

    config = load_config("configs/config.yaml")
    tuned = load_tuned_guards()

    print("=== LOADED GUARDS, EDGE FLAGS & SELECTION BRANCH (RAW FROM shield_tuned.json) ===")
    families = ["rand_base", "rand_no_time", "rand_plus"]
    versions = [("randomized", "families"), ("stress", "families_stress")]
    loaded_guards: dict[tuple[str, str], dict] = {}
    for fam in families:
        for v_name, grp in versions:
            entry = tuned.get(grp, {}).get(fam, {})
            best = entry.get("stage2", {}).get("best")
            if best:
                g = {
                    "up_guard": best["up_guard"],
                    "down_guard": best["down_guard"],
                    "queue_guard": best["queue_guard"],
                }
                loaded_guards[(fam, v_name)] = g
                ef = entry.get("edge_flags", {})
                sb = entry.get("selection_branch", "unknown")
                print(f"  {fam} [{v_name}]: {json.dumps(g)} | branch={sb} | edge_flags={json.dumps(ef)}")

    skip_stress = set()
    for fam in families:
        g_rand = loaded_guards.get((fam, "randomized"))
        g_str = loaded_guards.get((fam, "stress"))
        if g_rand and g_str and g_rand == g_str:
            print(f"IDENTICAL GUARDS for {fam} (randomized == stress): skipping duplicate stress rows.")
            skip_stress.add(fam)

    variant_map = {"rand_base": "base", "rand_no_time": "no_time", "rand_plus": "plus"}
    rows = []

    for mode in WORKLOADS:
        for fam in families:
            var = variant_map[fam]
            models = [
                PPO.load(f"results/models/ppo_seed{s}_{fam}.zip", device="cpu")
                for s in model_seeds
                if os.path.exists(f"results/models/ppo_seed{s}_{fam}.zip")
            ]
            if not models:
                continue
            bare = _eval_models(models, None, var, config, mode)
            rows.append({"workload": mode, "policy": f"PPO_{fam}", "mode_type": "bare", **bare})

            for v_name, _ in versions:
                if v_name == "stress" and fam in skip_stress:
                    continue
                g = loaded_guards.get((fam, v_name))
                if not g:
                    continue
                sh = _eval_models(models, g, var, config, mode)
                rows.append({"workload": mode, "policy": f"PPO_{fam}_{v_name}", "mode_type": "shielded", **sh})

        # Controls: PPO_fixed300k, PPO_stable
        for ctrl in ["PPO_fixed300k", "PPO_stable"]:
            p = f"results/models/{ctrl.lower()}.zip"
            if not os.path.exists(p):
                continue
            m = PPO.load(p, device="cpu")
            bare = _eval_models([m], None, "base", config, mode)
            rows.append({"workload": mode, "policy": ctrl, "mode_type": "bare", **bare})
            g = loaded_guards.get(("rand_base", "randomized"))
            if g:
                sh = _eval_models([m], g, "base", config, mode)
                rows.append({"workload": mode, "policy": f"{ctrl}_shielded", "mode_type": "shielded", **sh})

        # Guard-only
        g = loaded_guards.get(("rand_base", "randomized"))
        if g:
            go = _eval_models([_NoOpModel()], g, "base", config, mode)
            rows.append({"workload": mode, "policy": "guard_only", "mode_type": "guard_only", **go})

        # Tuned Baselines & Fixed VM
        prof = load_profile(config, mode="train")
        for bname in DEFAULTS:
            for source in ("tuned_train", "tuned_randomized"):
                params = params_for(bname, source, mode)
                pol = build_baseline(bname, params=params, config=config, profile=prof)
                eps = [_run_episode(build_env(config, mode, s), lambda o, p=pol: (int(p.predict(o)[0]), "none"), s) for s in EVAL_SEEDS]
                rows.append({"workload": mode, "policy": f"baseline_{bname}_{source}", "mode_type": "baseline", **_agg_episodes(eps)})
        fx = _best_fixed_vm(config, mode)
        rows.append({"workload": mode, "policy": f"fixed_vm_N{fx['n_vms']}", "mode_type": "fixed_vm", **fx})

    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "shield_comparison.csv"), index=False)
    print("\n=== FULL EVALUATION TABLE ===")
    print(df.to_string(index=False))

    print("\n=== AMENDMENT 2 CRITERION CHECK ===")
    for fam in families:
        for v_name, _ in versions:
            if v_name == "stress" and fam in skip_stress:
                continue
            pol = f"PPO_{fam}_{v_name}"
            sa = df[(df["policy"] == pol) & (df["workload"] == "shift_a")]
            sb = df[(df["policy"] == pol) & (df["workload"] == "shift_b")]
            if sa.empty or sb.empty:
                continue
            sa_sla, sa_cost, sa_s5 = float(sa["sla_pct"].iloc[0]), float(sa["avg_vms"].iloc[0]), int(sa["seeds_under_5"].iloc[0])
            sb_sla, sb_cost, sb_s5 = float(sb["sla_pct"].iloc[0]), float(sb["avg_vms"].iloc[0]), int(sb["seeds_under_5"].iloc[0])
            passed = (sa_sla < 5.0 and sa_s5 >= 4 and sa_cost < FIXED_VM_BAR["shift_a"]
                      and sb_sla < 5.0 and sb_s5 >= 4 and sb_cost < FIXED_VM_BAR["shift_b"])
            status = "PASS" if passed else "FAIL"
            print(
                f"  {pol}: {status} | shift_a SLA={sa_sla:.2f}% ({sa_s5}/5), cost={sa_cost:.2f} (<10.91) | "
                f"shift_b SLA={sb_sla:.2f}% ({sb_s5}/5), cost={sb_cost:.2f} (<13.85)"
            )

    print("\n=== EXPLORATORY GRID (shift_a & shift_b) ===")
    print("exploratory; guards were not tuned on these configs; for understanding only")
    for mode in ["shift_a", "shift_b"]:
        for fam in families:
            var = variant_map[fam]
            models = [
                PPO.load(f"results/models/ppo_seed{s}_{fam}.zip", device="cpu")
                for s in model_seeds
                if os.path.exists(f"results/models/ppo_seed{s}_{fam}.zip")
            ]
            if not models:
                continue
            bare = _eval_models(models, None, var, config, mode)
            print(f"  {mode} | {fam} bare: SLA={bare['sla_pct']:.2f}%, avg_VMs={bare['avg_vms']:.2f}, seeds<5%={bare['seeds_under_5']}")
            for ug in [0.5, 0.6, 0.7, 0.8, 0.9]:
                dg = round(ug - 0.15, 2)
                g = {"up_guard": ug, "down_guard": dg, "queue_guard": 0.5}
                sh = _eval_models(models, g, var, config, mode)
                print(f"  {mode} | {fam} up={ug} down={dg} q=0.5: SLA={sh['sla_pct']:.2f}%, avg_VMs={sh['avg_vms']:.2f}, seeds<5%={sh['seeds_under_5']}")


if __name__ == "__main__":
    main()
