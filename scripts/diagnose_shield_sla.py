"""Diagnostic for constant SLA in shield tuning (task 35e item 3)."""
import json
import os
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from src.agents.common import make_env
from src.agents.shield import ShieldedPolicy
from src.env.autoscale_env import load_config

CONFIG = load_config("configs/config.yaml")


def run_episode(model, shield, seed, variant="base"):
    env = make_env(CONFIG, seed=seed, mode="train", safety=True)
    obs, _ = env.reset(seed=seed)
    if shield is not None:
        expected_dim = 5
        if hasattr(model, "observation_space") and model is not None:
            expected_dim = model.observation_space.shape[0]
        if len(obs) != expected_dim:
            obs = obs[:expected_dim].copy()
    # workload params
    wl = env.workload
    params = {
        "base_rate": wl.base_rate,
        "cycle_amplitude": wl.cycle_amplitude,
        "cycle_period": wl.cycle_period,
        "spike_prob": wl.spike_prob,
        "spike_magnitude": wl.spike_magnitude,
        "spike_duration": wl.spike_duration,
    }
    done = False
    viols = []
    step = 0
    shield.reset() if shield is not None else None
    while not done:
        if shield is not None:
            action = shield.predict(obs, variant=variant)
        else:
            a = model.predict(obs, deterministic=True)
            action = int(np.asarray(a[0]).reshape(-1)[0]) if np.size(a[0]) > 0 else 1
        obs, r, term, trunc, info = env.step(int(action))
        done = bool(term or trunc)
        if info.get("sla_violation"):
            viols.append(step)
        step += 1
        # transform obs
        if shield is not None and model is not None:
            expected_dim = model.observation_space.shape[0]
            if len(obs) != expected_dim:
                obs = obs[:expected_dim].copy()
    sla_pct = 100.0 * (len(viols) / step) if step else 0.0
    return sla_pct, viols, params, seed


def main():
    lines = open("results/logs/shield_tuning_rand_base.jsonl").readlines()
    cands = {}
    for l in lines:
        c = json.loads(l)
        if c["candidate_index"] in (3, 6, 9):
            cands[c["candidate_index"]] = c

    model = PPO.load("results/models/ppo_seed0_rand_base.zip", device="cpu")
    variant = "base"

    policies = {}
    # bare PPO
    policies["bare_PPO"] = (model, None)
    # guard-only
    class NoOp:
        def predict(self, obs, deterministic=True):
            return np.array([1]), None
    for ci, c in cands.items():
        shield = ShieldedPolicy(model, c["up_guard"], c["down_guard"], c["queue_guard"])
        policies[f"candidate_{ci}"] = (model, shield)
    # guard-only with candidate 3 guards (representative)
    c3 = cands[3]
    go_shield = ShieldedPolicy(NoOp(), c3["up_guard"], c3["down_guard"], c3["queue_guard"])
    policies["guard_only"] = (None, go_shield)

    all_episodes = []  # list of (policy_name, model_seed, workload_seed, sla_pct, viols, params)
    for pname, (mdl, shd) in policies.items():
        for ms in range(5):
            for ws in range(10):
                # use model seed ms for model loading? Use same model file seed0 for all (only seed0 exists)
                m = model if mdl is not None else None
                sla, viols, params, seed = run_episode(m, shd, ws, variant)
                all_episodes.append((pname, ms, ws, sla, viols, params))

    # Print mean SLA per policy
    print("=== Mean SLA % per policy (50 episodes) ===")
    for pname in policies:
        eps = [e for e in all_episodes if e[0] == pname]
        mean_sla = float(np.mean([e[3] for e in eps]))
        print(f"{pname}: {mean_sla:.4f}%")

    # For each policy, 5 episodes with most violations
    print("\n=== Top 5 episodes by violation count ===")
    for pname in policies:
        eps = [e for e in all_episodes if e[0] == pname]
        ranked = sorted(eps, key=lambda e: len(e[4]), reverse=True)[:5]
        print(f"\n-- {pname} --")
        for e in ranked:
            _, ms, ws, sla, viols, params = e
            print(f"  model_seed={ms} workload_seed={ws} sla={sla:.4f}% n_viols={len(viols)} steps={viols}")
            print(f"     params={params}")


if __name__ == "__main__":
    main()