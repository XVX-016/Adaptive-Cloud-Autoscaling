"""Train Lagrangian PPO on the randomised workload."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.agents.common import set_global_seeds
from src.agents.lagrangian import (
    LagrangianCallback,
    LagrangianRewardWrapper,
    LagrangianState,
)
from src.agents.obs_variants import VARIANTS, make_obs_variant
from src.agents.randomized_env import RandomizedWorkloadEnv
from src.agents.robust_eval import VariantEvalCallback
from src.agents.train_robust import config_hash
from src.env.autoscale_env import load_config

DEFAULT_TIMESTEPS = 300_000
RESERVED_EVAL_SEEDS = {100, 101, 102, 103, 104}


def make_lagrangian_env(
    config: dict[str, Any],
    seed: int,
    variant: str,
    state: LagrangianState,
) -> VecNormalize:
    """Build a randomised-workload VecNormalize env with Lagrangian reward."""

    def _init() -> Monitor:
        env = RandomizedWorkloadEnv(config=config, seed=seed, mode="randomized")
        env = make_obs_variant(env, variant=variant)
        env = LagrangianRewardWrapper(env, state=state)
        return Monitor(env)

    return VecNormalize(DummyVecEnv([_init]), norm_obs=False, norm_reward=True)


def train_lagrangian(
    seed: int,
    timesteps: int = DEFAULT_TIMESTEPS,
    variant: str = "plus",
    out_dir: str | Path = "results",
    config_path: str = "configs/config.yaml",
    lambda_lr: float = 0.05,
    lambda_max: float = 20.0,
    tag: str | None = None,
) -> Path:
    """Train one Lagrangian PPO model and write model, logs, and sidecar JSON."""
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported observation variant: {variant}")
    if int(seed) in RESERVED_EVAL_SEEDS:
        raise ValueError(f"Seed {seed} is a reserved evaluation seed")

    config: dict[str, Any] = load_config(config_path)
    config["reward"]["w_scale"] = float(config["stable"]["w_scale"])
    train_cfg = config["train"]
    ppo_cfg = train_cfg["ppo"]
    eval_seeds = [int(s) for s in train_cfg["eval_seeds"]]

    set_global_seeds(seed)
    state = LagrangianState(
        lam=0.0,
        sla_limit=0.05,
        lr=float(lambda_lr),
        clip_min=0.0,
        clip_max=float(lambda_max),
    )
    vec_env = make_lagrangian_env(config, seed=seed, variant=variant, state=state)

    stem = f"ppo_seed{seed}_lagrangian_{tag}" if tag else f"ppo_seed{seed}_lagrangian"
    model_path = Path(out_dir) / "models" / f"{stem}.zip"
    eval_log_path = Path(out_dir) / "logs" / f"{stem}.csv"
    lambda_log_path = Path(out_dir) / "logs" / f"lagrangian_lambda_{stem}.csv"
    if model_path.exists() or model_path.with_suffix(".json").exists():
        raise FileExistsError(model_path)
    if eval_log_path.exists() or lambda_log_path.exists():
        # Preserve the interrupted pre-revision tuning logs.
        eval_log_path = eval_log_path.with_stem(stem + "_rev52")
        lambda_log_path = lambda_log_path.with_stem(lambda_log_path.stem + "_rev52")
        if eval_log_path.exists() or lambda_log_path.exists():
            raise FileExistsError(eval_log_path)
    os.makedirs(model_path.parent, exist_ok=True)
    os.makedirs(lambda_log_path.parent, exist_ok=True)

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

    callbacks = CallbackList(
        [
            LagrangianCallback(
                state=state,
                update_interval=2048,
                log_path=lambda_log_path,
            ),
            VariantEvalCallback(
                config=config,
                eval_seeds=eval_seeds,
                eval_freq=int(train_cfg["eval_freq"]),
                log_path=eval_log_path,
                variant=variant,
            ),
        ]
    )
    model.learn(total_timesteps=int(timesteps), callback=callbacks)
    model.save(str(model_path))
    vec_env.close()

    sidecar: dict[str, Any] = {
        "algo": "ppo_lagrangian",
        "variant": variant,
        "seed": int(seed),
        "num_timesteps": int(model.num_timesteps),
        "config_hash": config_hash(config),
        "reward": "lagrangian",
        "workload": "randomized",
        "lambda_lr": float(lambda_lr),
        "lambda_max": float(lambda_max),
        "final_lambda": float(state.lam),
        "model": model_path.name,
        "log": eval_log_path.name,
        "lambda_log": lambda_log_path.name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    model_path.with_suffix(".json").write_text(
        json.dumps(sidecar, indent=2), encoding="utf-8"
    )
    return model_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Lagrangian PPO training."""
    parser = argparse.ArgumentParser(description="Train Lagrangian PPO agents.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS)
    parser.add_argument("--variant", default="plus", choices=VARIANTS)
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--lambda-lr", type=float, default=0.05)
    parser.add_argument("--lambda-max", type=float, default=20.0)
    parser.add_argument("--tag", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    """CLI entry point for Lagrangian PPO training."""
    args = parse_args()
    for seed in args.seeds:
        path = train_lagrangian(
            seed=seed,
            timesteps=args.timesteps,
            variant=args.variant,
            out_dir=args.out_dir,
            lambda_lr=args.lambda_lr,
            lambda_max=args.lambda_max,
            tag=args.tag,
        )
        print(f"Saved Lagrangian PPO model to {path}")


if __name__ == "__main__":
    main()
