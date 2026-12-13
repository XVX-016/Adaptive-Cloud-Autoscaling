"""Two-stage tuning protocol for every baseline in the registry."""

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from src.baselines import tune_protocol as tp
from src.baselines.profile import load_profile
from src.env.autoscale_env import load_config

NAMES = [
    "threshold",
    "hpa_style",
    "target_tracking",
    "step_scaling",
    "scheduled",
    "predictive",
    "static",
]
MODES = ("train", "unseen")
EXTRA_MODES = ("randomized", "heldout:shift_a", "heldout:shift_b")
REWARDS = ("default", "stable")
OUT_DIR = Path("results/logs/baselines_tuned")
CANONICAL_PATH = Path("results/logs/best_baseline.json")


def _env_config(config: dict[str, Any], reward: str) -> dict[str, Any]:
    """Return a config copy with the reward weights for this setting."""
    cfg = copy.deepcopy(config)
    if reward == "stable":
        cfg["reward"]["w_scale"] = float(cfg["stable"]["w_scale"])
    return cfg


def _score_all(
    config: dict[str, Any],
    profile: dict[str, Any],
    name: str,
    candidates: list[dict[str, Any]],
    mode: str,
    seeds: list[int],
    workers: int,
) -> list[dict[str, Any]]:
    """Score every candidate in process workers and keep input order."""
    tasks = [(name, params, mode, seeds) for params in candidates]
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=tp.worker_init,
        initargs=(config, profile),
    ) as pool:
        return list(pool.map(tp.score_task, tasks, chunksize=8))


def tune_setting(
    name: str,
    mode: str,
    reward: str,
    config: dict[str, Any],
    profile: dict[str, Any],
    n_configs: int,
    top_k: int,
    stage1_seeds: list[int],
    stage2_seeds: list[int],
    seed: int,
    workers: int,
) -> dict[str, Any]:
    """Run stage 1 and stage 2 for one baseline, mode, and reward setting."""
    cfg = _env_config(config, reward)
    rng = np.random.default_rng(seed)
    candidates = tp.build_pool(cfg, name, n_configs, rng)

    stage1 = _score_all(cfg, profile, name, candidates, mode, stage1_seeds, workers)
    top = sorted(stage1, key=tp.rank_key)[:top_k]
    stage2 = _score_all(
        cfg, profile, name, [c["params"] for c in top], mode, stage2_seeds, workers
    )
    best = tp.select_best(stage2)
    stage1_best = next(c for c in stage1 if c["params"] == best["params"])

    ranges = tp.search_ranges(cfg, name)
    edges = tp.edge_params(best["params"], ranges)
    return {
        "name": name,
        "mode": mode,
        "reward": reward,
        "params": best["params"],
        "stage1": stage1_best,
        "stage2": {k: v for k, v in best.items() if k != "params"},
        "search_ranges": ranges,
        "on_range_edge": bool(edges),
        "edge_params": edges,
        "n_candidates": len(candidates),
        "top_k": top_k,
        "stage1_seeds": stage1_seeds,
        "stage2_seeds": stage2_seeds,
    }


def main() -> None:
    """Tune every baseline in all four settings and save JSON results."""
    parser = argparse.ArgumentParser(description="Two-stage baseline tuning.")
    parser.add_argument("--n-configs", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="Short smoke run.")
    parser.add_argument(
        "--workloads",
        default="train,unseen",
        help="Comma list: train, unseen, randomized, heldout:shift_a, heldout:shift_b.",
    )
    parser.add_argument("--rewards", default="default,stable")
    args = parser.parse_args()

    config = load_config("configs/config.yaml")
    tune_cfg = config["baselines"]["tune"]
    n_configs = int(args.n_configs or tune_cfg["n_configs"])
    top_k = int(args.top_k or tune_cfg["top_k"])
    stage1_seeds = [int(s) for s in tune_cfg["stage1_seeds"]]
    stage2_seeds = [int(s) for s in tune_cfg["stage2_seeds"]]
    if args.quick:
        n_configs, top_k = 3, 2
        stage1_seeds, stage2_seeds = stage1_seeds[:2], stage2_seeds[:2]
    workers = max(1, min(12, (os.cpu_count() or 2)))

    profile = load_profile(config, mode="train")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seed = int(tune_cfg["seed"])

    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    rewards = [r.strip() for r in args.rewards.split(",") if r.strip()]
    print(f"Stage 1 seeds {stage1_seeds}, stage 2 seeds {stage2_seeds}")
    print("name | mode | reward | params | s1 reward/sla | s2 reward/sla | edge")
    canonical: dict[str, Any] | None = None
    for index, name in enumerate(NAMES):
        for mode in workloads:
            for reward in rewards:
                result = tune_setting(
                    name,
                    mode,
                    reward,
                    config,
                    profile,
                    n_configs,
                    top_k,
                    stage1_seeds,
                    stage2_seeds,
                    seed + index,
                    workers,
                )
                slug = mode.replace("heldout:", "heldout_")
                out = OUT_DIR / f"{name}_{slug}_{reward}.json"
                out.write_text(json.dumps(result, indent=2), encoding="utf-8")
                if name == "threshold" and mode == "train" and reward == "default":
                    canonical = result
                edge = ",".join(result["edge_params"]) or "-"
                print(
                    f"{name} | {mode} | {reward} | {result['params']} | "
                    f"{result['stage1']['reward_mean']:.1f}/"
                    f"{result['stage1']['sla_mean']:.2f} | "
                    f"{result['stage2']['reward_mean']:.1f}/"
                    f"{result['stage2']['sla_mean']:.2f} | {edge}"
                )

    if canonical is None:
        print("No canonical threshold setting in this run; file left unchanged.")
        return
    params = canonical["params"]
    CANONICAL_PATH.write_text(
        json.dumps(
            {
                "scale_up_threshold": params["up_thr"],
                "scale_down_threshold": params["down_thr"],
                "cooldown_steps": params["cooldown"],
                "mean_reward": canonical["stage2"]["reward_mean"],
                "mean_sla_violation_pct": canonical["stage2"]["sla_mean"],
                "mean_cost": canonical["stage2"]["cost_mean"],
                "mean_latency": canonical["stage2"]["latency_mean"],
                "source": "threshold_train_default",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved canonical threshold to {CANONICAL_PATH}")


if __name__ == "__main__":
    main()
