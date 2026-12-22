"""Explicit model-seed evaluation, isolated from published five-seed files."""

import argparse
from pathlib import Path

import pandas as pd
from stable_baselines3 import DQN, PPO

from src.env.autoscale_env import load_config
from src.eval.model_guard import assert_full_models
from src.eval.rollout import evaluate_policy

from src.eval.seed_summary import GROUPS

DEFAULT = list(range(5))


def add_seeds(parser: argparse.ArgumentParser) -> None:
    """Keep workload seeds separate from the training seeds being compared."""
    parser.add_argument("--model-seeds", nargs="+", type=int, choices=range(10),
                        default=DEFAULT, help="Training seeds (default 0-4)")


def evaluate(group: str, seeds: list[int]) -> Path:
    """Evaluate one complete group and save one row per model and workload."""
    from src.eval.robust_eval import EVAL_SEEDS, MODES, make_env_factory, closed_stats

    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(range(10)):
        raise ValueError("Provide distinct model seeds in 0-9")
    seeds = sorted(seeds)
    config = load_config("configs/config.yaml")
    modes = MODES[:2] if group == "standard" else MODES
    rows = []
    for policy in GROUPS[group]:
        algo, _, suffix = policy.partition("_")
        variant = suffix.removeprefix("rand_") if suffix.startswith("rand_") else "base"
        paths = [Path("results/models") / f"{algo.lower()}_seed{s}{'_' if suffix else ''}{suffix}.zip"
                 for s in seeds]
        assert_full_models(paths, min_timesteps=100_000 if group == "standard" else 300_000)
        for seed, path in zip(seeds, paths):
            model = (PPO if algo == "PPO" else DQN).load(path, device="cpu")
            if model.seed != seed:
                raise ValueError(f"Seed mismatch in {path}")
            for mode in modes:
                factory = make_env_factory(config, mode, variant)
                episodes = evaluate_policy(factory, model, EVAL_SEEDS, mode=mode)
                means, _ = closed_stats(episodes)
                rows.append(dict(policy=policy, model_seed=seed, model=path.name,
                                 mode=mode.removeprefix("heldout:"), **means))
            print(f"{path.name}: {model.num_timesteps} steps", flush=True)
    key = "_".join(map(str, seeds))
    path = Path("results/logs") / f"study_{group}_{key}.csv"
    frame = pd.DataFrame(rows)
    if path.exists():
        pd.testing.assert_frame_equal(frame, pd.read_csv(path), rtol=1e-10, atol=1e-10)
    else:
        frame.to_csv(path, index=False, mode="x")
    print(f"Verified {len(frame)} rows for {path}")
    return path


def custom_study(*groups: str) -> bool:
    """Dispatch non-default runs without overwriting canonical baseline reports."""
    parser = argparse.ArgumentParser(description="Evaluate explicit model seeds separately.")
    add_seeds(parser)
    seeds = sorted(parser.parse_args().model_seeds)
    if seeds == DEFAULT:
        return False
    for group in groups:
        evaluate(group, seeds)
    return True
