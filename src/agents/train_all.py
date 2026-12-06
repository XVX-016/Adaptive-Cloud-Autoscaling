"""Batch training runner for DQN and PPO across all configured seeds."""

import argparse
import time
from pathlib import Path
from typing import Any

from src.agents.common import run_tag
from src.agents.train_dqn import train_dqn
from src.agents.train_ppo import train_ppo
from src.env.autoscale_env import load_config


def run_all(
    algos: list[str],
    safety: bool = True,
    stable: bool = False,
    mode: str = "train",
    timesteps: int | None = None,
    seeds: list[int] | None = None,
    config_path: str = "configs/config.yaml",
) -> None:
    """Train requested algorithms across specified or configured seeds, skipping existing models."""
    config: dict[str, Any] = load_config(config_path)
    model_suffix = str(config.get("stable", {}).get("model_suffix", "_stable"))
    train_seeds = (
        [int(s) for s in seeds]
        if seeds is not None
        else [int(s) for s in config["train"]["train_seeds"]]
    )
    trainers = {"dqn": train_dqn, "ppo": train_ppo}

    for algo in algos:
        trainer = trainers[algo]
        for seed in train_seeds:
            tag = run_tag(algo, seed, safety, stable=stable, model_suffix=model_suffix)
            model_path = Path("results/models") / f"{tag}.zip"
            if model_path.exists():
                print(f"[SKIP] {tag}: {model_path} already exists.")
                continue

            start = time.perf_counter()
            trainer(
                seed=seed,
                timesteps=timesteps,
                safety=safety,
                stable=stable,
                mode=mode,
                config_path=config_path,
            )
            elapsed = time.perf_counter() - start
            print(f"[DONE] {tag} in {elapsed:.2f}s -> {model_path}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for batch training."""
    parser = argparse.ArgumentParser(description="Run all RL training seeds.")
    parser.add_argument(
        "--algo",
        type=str,
        choices=["dqn", "ppo", "all"],
        default="all",
        help="Algorithm filter.",
    )
    parser.add_argument(
        "--no-safety",
        action="store_true",
        help="Disable SLA penalty weight for ablation.",
    )
    parser.add_argument(
        "--stable",
        action="store_true",
        help="Enable scaling-stability penalty and _stable suffix.",
    )
    parser.add_argument(
        "--mode", type=str, default="train", help="Workload mode (train/unseen)."
    )
    parser.add_argument(
        "--timesteps", type=int, default=None, help="Override total timesteps."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of seeds to run (default: train_seeds from config).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for batch training."""
    args = parse_args()
    algos = ["dqn", "ppo"] if args.algo == "all" else [args.algo]
    run_all(
        algos=algos,
        safety=not args.no_safety,
        stable=args.stable,
        mode=args.mode,
        timesteps=args.timesteps,
        seeds=args.seeds,
    )


if __name__ == "__main__":
    main()
