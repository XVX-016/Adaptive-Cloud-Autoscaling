"""Helper utilities for the RL Cloud Autoscaler Streamlit dashboard."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import yaml
from stable_baselines3 import DQN, PPO

from src.baselines.threshold_autoscaler import ThresholdAutoscaler
from src.env.autoscale_env import AutoscaleEnv

POLICY_COLORS: dict[str, str] = {
    "Threshold (tuned)": "#636EFA",
    "Threshold": "#636EFA",
    "DQN": "#EF553B",
    "PPO": "#00CC96",
    "DQN_stable": "#AB63FA",
    "PPO_stable": "#FFA15A",
    "DQN (no safety)": "#FECB52",
    "PPO (no safety)": "#FF6692",
}

RL_POLICIES = ["DQN", "PPO", "DQN_stable", "PPO_stable"]


@st.cache_data
def load_config_cached(path: str = "configs/config.yaml") -> dict[str, Any] | None:
    """Load YAML configuration file."""
    p = Path(path)
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_data
def load_csv_cached(path: str) -> pd.DataFrame | None:
    """Load a CSV file if it exists, otherwise return None."""
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_csv(p)


@st.cache_data
def load_json_cached(path: str) -> dict[str, Any] | None:
    """Load a JSON file if it exists, otherwise return None."""
    p = Path(path)
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _model_filename(policy: str, seed: int) -> str:
    """Return expected model zip filename for a policy and seed."""
    algo = "dqn" if policy.startswith("DQN") else "ppo"
    suffix = "_stable" if policy.endswith("_stable") else ""
    return f"{algo}_seed{seed}{suffix}.zip"


def available_seeds(policy: str, models_dir: str = "results/models") -> list[int]:
    """Return sorted list of available trained model seeds for a policy."""
    d = Path(models_dir)
    if not d.exists():
        return []
    algo = "dqn" if policy.startswith("DQN") else "ppo"
    suffix = "_stable" if policy.endswith("_stable") else ""
    pattern = re.compile(rf"^{algo}_seed(\d+){re.escape(suffix)}\.zip$")
    seeds: list[int] = []
    for p in d.iterdir():
        m = pattern.match(p.name)
        if m:
            seeds.append(int(m.group(1)))
    return sorted(seeds)


def best_seed_for_policy(
    policy: str,
    per_seed_df: pd.DataFrame | None,
    seeds: list[int],
) -> int | None:
    """Return the best-reward seed from per-seed results CSV, or first available."""
    if not seeds:
        return None
    if per_seed_df is not None and not per_seed_df.empty:
        sub = per_seed_df[
            (per_seed_df["policy"] == policy) & (per_seed_df["mode"] == "train")
        ]
        if not sub.empty:
            best_row = sub.loc[sub["total_reward"].idxmax()]
            m = re.search(r"seed(\d+)", str(best_row["model"]))
            if m and int(m.group(1)) in seeds:
                return int(m.group(1))
    return seeds[0]


@st.cache_resource
def load_rl_model(policy: str, seed: int, models_dir: str = "results/models") -> Any:
    """Load a trained SB3 DQN or PPO model from disk."""
    path = Path(models_dir) / _model_filename(policy, seed)
    if not path.exists():
        return None
    cls = DQN if policy.startswith("DQN") else PPO
    return cls.load(str(path), device="cpu")


def run_episode(
    policy: str,
    eval_seed: int,
    mode: str,
    config: dict[str, Any],
    model_seed: int | None = None,
) -> tuple[pd.DataFrame, dict[str, float]] | None:
    """Run one evaluation episode for a policy and return step trace + summary."""
    env = AutoscaleEnv(config=config, mode=mode)
    obs, _ = env.reset(seed=eval_seed)

    if policy == "Threshold (tuned)":
        json_path = (
            "results/logs/best_baseline_unseen.json"
            if mode == "unseen" and Path("results/logs/best_baseline_unseen.json").exists()
            else "results/logs/best_baseline.json"
        )
        best = load_json_cached(json_path) or config["baseline"]
        agent: Any = ThresholdAutoscaler(
            up_thr=float(best["scale_up_threshold"]),
            down_thr=float(best["scale_down_threshold"]),
            cooldown=int(best["cooldown_steps"]),
        )
        predict_fn = lambda o: agent.act(o)
    else:
        if model_seed is None:
            return None
        model = load_rl_model(policy, model_seed)
        if model is None:
            return None
        predict_fn = lambda o: int(model.predict(o, deterministic=True)[0])

    rows: list[dict[str, float | int]] = []
    done = False
    step_idx = 0
    while not done:
        action = int(predict_fn(obs))
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        rows.append(
            {
                "step": step_idx,
                "load": info["load"],
                "vm_count": info["vm_count"],
                "latency": info["latency"],
                "cost": info["cost"],
                "sla_violation": info["sla_violation"],
                "action": action,
                "reward": reward,
            }
        )
        step_idx += 1

    df = pd.DataFrame(rows)
    summary = {
        "total_cost": float(df["cost"].sum()),
        "avg_latency": float(df["latency"].mean()),
        "sla_violation_pct": float(df["sla_violation"].mean() * 100.0),
        "scaling_actions": int((df["action"] != 1).sum()),
    }
    return df, summary


@st.cache_data
def load_learning_curves(logs_dir: str = "results/logs") -> dict[str, pd.DataFrame]:
    """Aggregate training eval CSVs into mean and std per timestep for each policy."""
    d = Path(logs_dir)
    if not d.exists():
        return {}
    curves: dict[str, pd.DataFrame] = {}
    for policy in RL_POLICIES:
        algo = "dqn" if policy.startswith("DQN") else "ppo"
        suffix = "_stable" if policy.endswith("_stable") else ""
        pattern = re.compile(rf"^{algo}_seed(\d+){re.escape(suffix)}\.csv$")
        dfs: list[pd.DataFrame] = []
        for p in d.iterdir():
            if pattern.match(p.name):
                dfs.append(pd.read_csv(p))
        if dfs:
            combined = pd.concat(dfs, ignore_index=True)
            agg = (
                combined.groupby("timestep")["mean_reward"]
                .agg(["mean", "std"])
                .reset_index()
                .fillna(0.0)
            )
            curves[policy] = agg
    return curves
