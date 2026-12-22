"""Train a PPO autoscaling agent from configs/config.yaml."""

import argparse
import os
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO

from src.agents.common import (
    SlaEvalCallback,
    make_train_env,
    run_tag,
    set_global_seeds,
)
from src.env.autoscale_env import load_config


def train_ppo(
    seed: int,
    timesteps: int | None = None,
    safety: bool = True,
    stable: bool = False,
    mode: str = "train",
    config_path: str = "configs/config.yaml",
    out_dir: str | Path = "results",
) -> Path:
    """Train a PPO model, log evaluation curves, and save the final checkpoint.

    Models go to <out_dir>/models and logs to <out_dir>/logs.
    """
    config: dict[str, Any] = load_config(config_path)
    if stable:
        config["reward"]["w_scale"] = float(config["stable"]["w_scale"])
    model_suffix = str(config.get("stable", {}).get("model_suffix", "_stable"))
    train_cfg = config["train"]
    ppo_cfg = train_cfg["ppo"]

    total_timesteps = int(
        timesteps if timesteps is not None else train_cfg["total_timesteps"]
    )
    eval_freq = int(train_cfg["eval_freq"])
    eval_seeds = [int(s) for s in train_cfg["eval_seeds"]]

    set_global_seeds(seed)
    vec_env = make_train_env(config, seed=seed, mode=mode, safety=safety)

    tag = run_tag("ppo", seed, safety, stable=stable, model_suffix=model_suffix)
    log_path = Path(out_dir) / "logs" / f"{tag}.csv"
    model_path = Path(out_dir) / "models" / f"{tag}.zip"
    os.makedirs(model_path.parent, exist_ok=True)

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=float(ppo_cfg["learning_rate"]),
        n_steps=int(ppo_cfg["n_steps"]),
        batch_size=int(ppo_cfg["batch_size"]),
        gamma=float(ppo_cfg["gamma"]),
        gae_lambda=float(ppo_cfg["gae_lambda"]),
        ent_coef=float(ppo_cfg["ent_coef"]),
        clip_range=float(ppo_cfg["clip_range"]),
        seed=seed,
        device="cpu",
        verbose=0,
    )

    callback = SlaEvalCallback(
        config=config,
        eval_seeds=eval_seeds,
        eval_freq=eval_freq,
        log_path=log_path,
        mode=mode,
    )
    model.learn(total_timesteps=total_timesteps, callback=callback)
    model.save(str(model_path))
    vec_env.close()
    return model_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for PPO training."""
    parser = argparse.ArgumentParser(description="Train PPO autoscaler.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--timesteps", type=int, default=None, help="Override total timesteps."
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
    parser.add_argument("--mode", type=str, default="train", help="Workload mode (train/unseen).")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results",
        help="Output base folder: models go to <out-dir>/models, logs to <out-dir>/logs.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for PPO training."""
    args = parse_args()
    model_path = train_ppo(
        seed=args.seed,
        timesteps=args.timesteps,
        safety=not args.no_safety,
        stable=args.stable,
        mode=args.mode,
        out_dir=args.out_dir,
    )
    print(f"Saved PPO model to {model_path}")


if __name__ == "__main__":
    main()
