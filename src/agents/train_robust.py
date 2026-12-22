"""Robust training: randomised workload plus an observation variant."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.agents.common import set_global_seeds
from src.agents.obs_variants import VARIANTS, make_obs_variant
from src.agents.randomized_env import RandomizedWorkloadEnv
from src.agents.robust_eval import VariantEvalCallback
from src.env.autoscale_env import load_config

ALGOS = ("dqn", "ppo")
DEFAULT_TIMESTEPS = 300_000


def config_hash(config: dict[str, Any]) -> str:
    """Return a stable SHA-256 hash of the resolved config."""
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def robust_tag(
    algo: str, seed: int, variant: str, fixed_workload: bool = False
) -> str:
    """Return the model and log stem for a robust or fixed-workload run."""
    if fixed_workload:
        return f"{algo}_seed{seed}_fixed300k"
    return f"{algo}_seed{seed}_rand_{variant}"


def make_robust_env(
    config: dict[str, Any],
    seed: int,
    variant: str,
    fixed_workload: bool = False,
) -> VecNormalize:
    """Build a train env with the chosen workload mode and observation variant."""
    mode = "train" if fixed_workload else "randomized"

    def _init() -> Monitor:
        env = RandomizedWorkloadEnv(config=config, seed=seed, mode=mode)
        return Monitor(make_obs_variant(env, variant=variant))

    return VecNormalize(DummyVecEnv([_init]), norm_obs=False, norm_reward=True)


def build_model(algo: str, vec_env: VecNormalize, config: dict[str, Any], seed: int):
    """Create a DQN or PPO model with the existing agent hyperparameters."""
    train_cfg = config["train"]
    if algo == "dqn":
        cfg = train_cfg["dqn"]
        return DQN(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=float(cfg["learning_rate"]),
            buffer_size=int(cfg["buffer_size"]),
            batch_size=int(cfg["batch_size"]),
            gamma=float(cfg["gamma"]),
            exploration_fraction=float(cfg["exploration_fraction"]),
            target_update_interval=int(cfg["target_update_interval"]),
            seed=seed,
            device="cpu",
            verbose=0,
        )
    if algo == "ppo":
        cfg = train_cfg["ppo"]
        return PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=float(cfg["learning_rate"]),
            n_steps=int(cfg["n_steps"]),
            batch_size=int(cfg["batch_size"]),
            gamma=float(cfg["gamma"]),
            gae_lambda=float(cfg["gae_lambda"]),
            ent_coef=float(cfg["ent_coef"]),
            clip_range=float(cfg["clip_range"]),
            seed=seed,
            device="cpu",
            verbose=0,
        )
    raise ValueError(f"Unsupported algorithm: {algo}")


def train_robust(
    algo: str,
    variant: str,
    seed: int,
    timesteps: int = DEFAULT_TIMESTEPS,
    out_dir: str | Path = "results",
    config_path: str = "configs/config.yaml",
    fixed_workload: bool = False,
) -> Path:
    """Train one robust or fixed-workload model and write model, log, and sidecar JSON."""
    if fixed_workload:
        variant = "base"
    if algo not in ALGOS:
        raise ValueError(f"Unsupported algorithm: {algo}")
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported observation variant: {variant}")
    if int(seed) in (100, 101, 102, 103, 104):
        raise ValueError(f"Seed {seed} is a reserved evaluation seed")

    config: dict[str, Any] = load_config(config_path)
    config["reward"]["w_scale"] = float(config["stable"]["w_scale"])
    train_cfg = config["train"]
    eval_seeds = [int(s) for s in train_cfg["eval_seeds"]]

    set_global_seeds(seed)
    vec_env = make_robust_env(
        config, seed=seed, variant=variant, fixed_workload=fixed_workload
    )
    tag = robust_tag(algo, seed, variant, fixed_workload=fixed_workload)
    model_path = Path(out_dir) / "models" / f"{tag}.zip"
    log_path = Path(out_dir) / "logs" / f"{tag}.csv"
    if model_path.exists() or model_path.with_suffix(".json").exists() or log_path.exists():
        raise FileExistsError(f"Existing training artifacts for {tag}")
    os.makedirs(model_path.parent, exist_ok=True)

    model = build_model(algo, vec_env, config, seed)
    callback = VariantEvalCallback(
        config=config,
        eval_seeds=eval_seeds,
        eval_freq=int(train_cfg["eval_freq"]),
        log_path=log_path,
        variant=variant,
    )
    model.learn(total_timesteps=int(timesteps), callback=callback)
    model.save(str(model_path))
    vec_env.close()

    sidecar: dict[str, Any] = {
        "algo": algo,
        "variant": variant,
        "seed": int(seed),
        "num_timesteps": int(model.num_timesteps),
        "config_hash": config_hash(config),
        "reward": "stable",
        "workload": "fixed" if fixed_workload else "randomized",
        "model": model_path.name,
        "log": log_path.name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (model_path.with_suffix(".json")).write_text(
        json.dumps(sidecar, indent=2), encoding="utf-8"
    )
    return model_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for robust training."""
    parser = argparse.ArgumentParser(description="Train a robust autoscaling agent.")
    parser.add_argument("--algo", required=True, choices=ALGOS)
    parser.add_argument("--variant", default="base", choices=VARIANTS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS)
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--fixed-workload", action="store_true")
    return parser.parse_args()


def main() -> None:
    """CLI entry point for one robust training run."""
    args = parse_args()
    path = train_robust(
        algo=args.algo,
        variant=args.variant,
        seed=args.seed,
        timesteps=args.timesteps,
        out_dir=args.out_dir,
        fixed_workload=args.fixed_workload,
    )
    print(f"Saved robust model to {path}")


if __name__ == "__main__":
    main()
