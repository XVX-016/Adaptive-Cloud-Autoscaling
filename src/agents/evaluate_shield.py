"""Evaluate shielded policies using existing PPO models."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents.common import make_env
from src.agents.shield import ShieldedPolicy
from src.env.autoscale_env import load_config


def evaluate_model_with_shield(
    model_path: str,
    config: dict,
    eval_seeds: list,
    mode: str = "train",
    up_guard: float = 0.6,
    down_guard: float = 0.3,
    queue_guard: float = 0.5,
    variant: str = "base",
):
    """Evaluate a PPO model with a safety shield.

    Returns metrics for the evaluation.
    """
    # Load the model
    from stable_baselines3 import PPO
    model = PPO.load(model_path, device="cpu")

    # Get the model's expected observation space size
    obs_space = model.observation_space
    expected_dim = obs_space.shape[0] if hasattr(obs_space, "shape") else 5

    # Create shielded policy
    shield = ShieldedPolicy(
        policy=model,
        up_guard=up_guard,
        down_guard=down_guard,
        queue_guard=queue_guard,
    )

    # Create environment
    env = make_env(config, seed=42, mode=mode, safety=True)

    # Run evaluation episodes
    rows = []
    for seed in eval_seeds:
        env.seed = seed
        env.reset(seed=seed)

        # Run episode with shield (keep base 5-dim obs; shield adapts to variant)
        obs, _ = env.reset(seed=seed)

        done = False
        episode_rewards = []
        episode_sla_violations = []
        episode_costs = []
        episode_latencies = []
        episode_vm_counts = []
        episode_loads = []
        episode_sla_violations = []
        episode_scaling_actions = 0
        episode_scale_flips = 0
        prev_dir = None

        while not done:
            # Get action from shielded policy (returns int, not tuple)
            action = shield.predict(obs, deterministic=True, variant=variant)
            act_int = int(action)

            obs, reward, terminated, truncated, info = env.step(act_int)
            done = bool(terminated or truncated)

            if act_int != 1:
                episode_scaling_actions += 1
                if prev_dir is not None and act_int != prev_dir:
                    episode_scale_flips += 1
            prev_dir = act_int

            episode_rewards.append(float(reward))
            episode_sla_violations.append(int(info.get("sla_violation", 0)))
            episode_costs.append(float(info["cost"]))
            episode_latencies.append(float(info["latency"]))
            episode_vm_counts.append(int(info["vm_count"]))
            episode_loads.append(float(info["load"]))

        # Calculate mean sla_violation_pct for this seed
        sla_pct = float(100.0 * np.mean(episode_sla_violations)) if episode_sla_violations else 0.0

        rows.append({
            "seed": seed,
            "total_reward": float(np.sum(episode_rewards)),
            "reward_excl_scale": float(np.sum(episode_rewards)),
            "avg_cost": float(np.mean(episode_costs)) if episode_costs else 0.0,
            "avg_latency": float(np.mean(episode_latencies)) if episode_latencies else 0.0,
            "sla_violation_pct": sla_pct,
            "avg_vm_count": float(np.mean(episode_vm_counts)) if episode_vm_counts else 0.0,
            "scaling_actions": float(episode_scaling_actions),
            "scale_flips": float(episode_scale_flips),
        })

    # Calculate mean and std
    if rows:
        df = pd.DataFrame(rows)
        # Exclude the seed column from the aggregates so the summary rows keep
        # the "mean"/"std" labels. Before this fix df.mean() overwrote "seed"
        # with 0.0, so summary rows were never filtered out by callers.
        numeric = df.drop(columns=["seed"])
        mean_row = {"seed": "mean", **numeric.mean().to_dict()}
        std_row = {"seed": "std", **numeric.std(ddof=0).to_dict()}
        return pd.concat(
            [pd.DataFrame(rows), pd.DataFrame([mean_row, std_row])], ignore_index=True
        )
    else:
        return pd.DataFrame()


def run_full_evaluation(
    model_families: list,
    config_path: str = "configs/config.yaml",
    eval_seeds: list = None,
    shift_configs: dict = None,
):
    """Run full evaluation of shielded policies.

    Evaluates on:
    - train workload (seeds 0-4 or 100-104 depending on config)
    - unseen workload
    - shift_a and shift_b configs
    """
    if eval_seeds is None:
        eval_seeds = [100, 101, 102, 103, 104]

    if shift_configs is None:
        shift_configs = {
            "shift_a": {
                "base_rate": 120.0,
                "cycle_amplitude": 170.0,
                "cycle_period": 30,
                "spike_prob": 0.10,
                "spike_magnitude": 280.0,
                "spike_duration": 10,
            },
            "shift_b": {
                "base_rate": 190.0,
                "cycle_amplitude": 80.0,
                "cycle_period": 100,
                "spike_prob": 0.05,
                "spike_magnitude": 420.0,
                "spike_duration": 12,
            },
        }

    config = load_config(config_path)

    results = []

    for family_name, model_path in model_families:
        print(f"\nEvaluating family: {family_name}")
        print(f"  Model: {model_path}")

        # Check if model exists
        if not os.path.exists(model_path):
            print(f"  Model not found, skipping...")
            # Still add entry with NaN values
            results.append({
                "family": family_name,
                "model_path": model_path,
                "up_guard": 0.6,
                "down_guard": 0.3,
                "queue_guard": 0.5,
                "train_sla": None,
                "train_reward": None,
                "shift_a_sla": None,
                "shift_a_reward": None,
                "shift_b_sla": None,
                "shift_b_reward": None,
            })
            continue

        # Get model info for observation dimension handling
        from stable_baselines3 import PPO
        model = PPO.load(model_path, device="cpu")
        obs_space = model.observation_space
        expected_dim = obs_space.shape[0] if hasattr(obs_space, "shape") else 5

        # Use default guards
        up_guard = 0.6
        down_guard = 0.3
        queue_guard = 0.5

        # Evaluate on training config
        print("  Evaluating on train config...")
        try:
            train_metrics = evaluate_model_with_shield(
                model_path,
                config,
                eval_seeds[:5],
                mode="train",
                up_guard=up_guard,
                down_guard=down_guard,
                queue_guard=queue_guard,
            )
            _ts = train_metrics
            if not _ts.empty and "seed" in _ts.columns:
                _ts = _ts[~_ts["seed"].isin(["mean", "std"])]
            print(f"    SLA: {_ts['sla_violation_pct'].mean():.2f}%")
        except Exception as e:
            print(f"    Error: {e}")
            train_metrics = pd.DataFrame()

        # Evaluate on shift_a
        print("  Evaluating on shift_a...")
        # Update config with shift_a parameters
        shift_a_config = config.copy()
        shift_a_config["env"]["base_rate"] = shift_configs["shift_a"]["base_rate"]
        shift_a_config["env"]["cycle_amplitude"] = shift_configs["shift_a"][
            "cycle_amplitude"
        ]
        shift_a_config["env"]["cycle_period"] = shift_configs["shift_a"]["cycle_period"]
        shift_a_config["env"]["spike_prob"] = shift_configs["shift_a"]["spike_prob"]
        shift_a_config["env"]["spike_magnitude"] = shift_configs["shift_a"][
            "spike_magnitude"
        ]
        shift_a_config["env"]["spike_duration"] = shift_configs["shift_a"][
            "spike_duration"
        ]

        try:
            shift_a_metrics = evaluate_model_with_shield(
                model_path,
                shift_a_config,
                eval_seeds[:5],
                mode="unseen",
                up_guard=up_guard,
                down_guard=down_guard,
                queue_guard=queue_guard,
            )
            _sa = shift_a_metrics
            if not _sa.empty and "seed" in _sa.columns:
                _sa = _sa[~_sa["seed"].isin(["mean", "std"])]
            print(f"    SLA: {_sa['sla_violation_pct'].mean():.2f}%")
        except Exception as e:
            print(f"    Error: {e}")
            shift_a_metrics = pd.DataFrame()

        # Evaluate on shift_b
        print("  Evaluating on shift_b...")
        shift_b_config = config.copy()
        shift_b_config["env"]["base_rate"] = shift_configs["shift_b"]["base_rate"]
        shift_b_config["env"]["cycle_amplitude"] = shift_configs["shift_b"][
            "cycle_amplitude"
        ]
        shift_b_config["env"]["cycle_period"] = shift_configs["shift_b"]["cycle_period"]
        shift_b_config["env"]["spike_prob"] = shift_configs["shift_b"]["spike_prob"]
        shift_b_config["env"]["spike_magnitude"] = shift_configs["shift_b"][
            "spike_magnitude"
        ]
        shift_b_config["env"]["spike_duration"] = shift_configs["shift_b"]["spike_duration"]

        try:
            shift_b_metrics = evaluate_model_with_shield(
                model_path,
                shift_b_config,
                eval_seeds[:5],
                mode="unseen",
                up_guard=up_guard,
                down_guard=down_guard,
                queue_guard=queue_guard,
            )
            _sb = shift_b_metrics
            if not _sb.empty and "seed" in _sb.columns:
                _sb = _sb[~_sb["seed"].isin(["mean", "std"])]
            print(f"    SLA: {_sb['sla_violation_pct'].mean():.2f}%")
        except Exception as e:
            print(f"    Error: {e}")
            shift_b_metrics = pd.DataFrame()

        # Store results
        results.append(
            {
                "family": family_name,
                "model_path": model_path,
                "up_guard": up_guard,
                "down_guard": down_guard,
                "queue_guard": queue_guard,
                "train_sla": (
                    float(train_metrics.loc[~train_metrics["seed"].isin(["mean", "std"]), "sla_violation_pct"].mean())
                    if not train_metrics.empty and "sla_violation_pct" in train_metrics.columns and "seed" in train_metrics.columns
                    else (float(train_metrics["sla_violation_pct"].mean()) if not train_metrics.empty and "sla_violation_pct" in train_metrics.columns else None)
                ),
                "train_reward": (
                    float(train_metrics.loc[~train_metrics["seed"].isin(["mean", "std"]), "reward_excl_scale"].mean())
                    if not train_metrics.empty and "reward_excl_scale" in train_metrics.columns and "seed" in train_metrics.columns
                    else (float(train_metrics["reward_excl_scale"].mean()) if not train_metrics.empty and "reward_excl_scale" in train_metrics.columns else None)
                ),
                "shift_a_sla": (
                    float(shift_a_metrics.loc[~shift_a_metrics["seed"].isin(["mean", "std"]), "sla_violation_pct"].mean())
                    if not shift_a_metrics.empty and "sla_violation_pct" in shift_a_metrics.columns and "seed" in shift_a_metrics.columns
                    else (float(shift_a_metrics["sla_violation_pct"].mean()) if not shift_a_metrics.empty and "sla_violation_pct" in shift_a_metrics.columns else None)
                ),
                "shift_a_reward": (
                    float(shift_a_metrics.loc[~shift_a_metrics["seed"].isin(["mean", "std"]), "reward_excl_scale"].mean())
                    if not shift_a_metrics.empty and "reward_excl_scale" in shift_a_metrics.columns and "seed" in shift_a_metrics.columns
                    else (float(shift_a_metrics["reward_excl_scale"].mean()) if not shift_a_metrics.empty and "reward_excl_scale" in shift_a_metrics.columns else None)
                ),
                "shift_b_sla": (
                    float(shift_b_metrics.loc[~shift_b_metrics["seed"].isin(["mean", "std"]), "sla_violation_pct"].mean())
                    if not shift_b_metrics.empty and "sla_violation_pct" in shift_b_metrics.columns and "seed" in shift_b_metrics.columns
                    else (float(shift_b_metrics["sla_violation_pct"].mean()) if not shift_b_metrics.empty and "sla_violation_pct" in shift_b_metrics.columns else None)
                ),
                "shift_b_reward": (
                    float(shift_b_metrics.loc[~shift_b_metrics["seed"].isin(["mean", "std"]), "reward_excl_scale"].mean())
                    if not shift_b_metrics.empty and "reward_excl_scale" in shift_b_metrics.columns and "seed" in shift_b_metrics.columns
                    else (float(shift_b_metrics["reward_excl_scale"].mean()) if not shift_b_metrics.empty and "reward_excl_scale" in shift_b_metrics.columns else None)
                ),
            }
        )

    return pd.DataFrame(results)


if __name__ == "__main__":
    # Define model families to evaluate
    # Using the rand_base, rand_no_time, rand_plus models with PPO seeds 0-4
    # Also include control models
    model_families = [
        ("PPO_rand_base", "results/models/ppo_seed0_rand_base.zip"),
        ("PPO_rand_no_time", "results/models/ppo_seed0_rand_no_time.zip"),
        ("PPO_rand_plus", "results/models/ppo_seed0_rand_plus.zip"),
        ("PPO_fixed300k", "results/models/ppo_seed0_fixed300k.zip"),
        ("PPO_stable", "results/models/ppo_seed0_stable.zip"),
    ]

    # Run evaluation
    results_df = run_full_evaluation(model_families)

    # Print summary
    print("\n\n=== Evaluation Summary ===")
    if not results_df.empty:
        print(results_df.to_string(index=False))
    else:
        print("No results obtained (evaluation had errors).")

    # Save results
    output_dir = Path("results/logs")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save CSV
    csv_path = output_dir / "shield_comparison.csv"
    if not results_df.empty:
        results_df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    # Save MD summary
    md_path = output_dir / "shield_comparison.md"
    with open(md_path, "w") as f:
        f.write("# Shield Comparison Results\n\n")
        if not results_df.empty:
            f.write(results_df.to_csv(index=False))
        else:
            f.write("No evaluation results available.\n")
    print(f"Results saved to {md_path}")