"""Temporary diagnostic: compare logged tuning metrics with a fixed re-run."""
import json

import numpy as np
import torch

torch.set_num_threads(1)

from src.env.autoscale_env import load_config
from src.agents.evaluate_shield import evaluate_model_with_shield

cfg = load_config("configs/config.yaml")
variant_map = {"rand_base": "base", "rand_no_time": "no_time", "rand_plus": "plus"}

for fam, suffix in (("rand_base", ""), ("rand_base", "_stress")):
    ent = json.loads(open(f"results/logs/shield_tuning_{fam}{suffix}.jsonl").readline())
    up, dn, q = ent["up_guard"], ent["down_guard"], ent["queue_guard"]
    slas, rewards = [], []
    for ms in range(5):
        for ws in range(10):
            if suffix == "_stress":
                import copy
                from src.agents.tune_shield import stress_corner_params

                ec = copy.deepcopy(cfg)
                ec["workload"] = {**cfg.get("workload", {}), **stress_corner_params(cfg, ws)}
            else:
                ec = cfg
            df = evaluate_model_with_shield(
                f"results/models/ppo_seed{ms}_{fam}.zip",
                ec,
                [ws],
                mode="train",
                up_guard=up,
                down_guard=dn,
                queue_guard=q,
                variant=variant_map[fam],
            )
            per = df[~df["seed"].isin(["mean", "std"])]
            slas.append(float(per["sla_violation_pct"].mean()))
            rewards.append(float(per["reward_excl_scale"].mean()))
    print(
        f"{fam}{suffix} logged sla={ent['mean_sla']:.6f} reward={ent['mean_reward']:.4f} | "
        f"fixed sla={np.mean(slas):.6f} reward={np.mean(rewards):.4f}"
    )
