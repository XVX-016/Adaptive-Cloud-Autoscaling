"""Spike adaptation and post-spike latency/SLA metrics for autoscaling policies."""

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from stable_baselines3 import DQN, PPO

from src.baselines.load_tuned import load_tuned_baseline
from src.env.autoscale_env import AutoscaleEnv, load_config
from src.eval.rollout import run_episode


def _select_best_model(
    algo_cls: Any,
    prefix: str,
    train_seeds: list[int],
    env: AutoscaleEnv,
    eval_seed: int,
) -> tuple[Any, int]:
    """Select the model seed with the highest total reward on eval_seed."""
    best_model, best_seed, best_reward = None, train_seeds[0], -np.inf
    for s in train_seeds:
        path = Path("results/models") / f"{prefix}_seed{s}.zip"
        if not path.exists():
            continue
        model = algo_cls.load(path, device="cpu")
        ep = run_episode(env, model, eval_seed)
        if ep["total_reward"] > best_reward:
            best_reward, best_model, best_seed = ep["total_reward"], model, s
    if best_model is None:
        raise FileNotFoundError(f"No models found for prefix '{prefix}'.")
    return best_model, best_seed


def detect_spike_onsets(
    load: np.ndarray,
    start_step: int = 20,
    window: int = 20,
    spike_factor: float = 1.5,
) -> list[int]:
    """Return spike onset indices where load > spike_factor * rolling_mean after start_step."""
    rolling_mean = (
        pd.Series(load).rolling(window=window, min_periods=1).mean().to_numpy()
    )
    is_spike = load > (spike_factor * rolling_mean)
    onsets: list[int] = []
    i = start_step
    while i < len(load):
        if is_spike[i]:
            onsets.append(i)
            while i < len(load) and is_spike[i]:
                i += 1
        else:
            i += 1
    return onsets


def _spike_window_stats(
    ep: dict[str, Any], onsets: list[int], sla_thr: float, horizon: int = 15
) -> tuple[list[float], list[int]]:
    """Compute peak latency and SLA-violation steps within horizon steps of each onset."""
    peaks: list[float] = []
    viol_steps: list[int] = []
    lat = ep["latency"]
    for idx in onsets:
        win = lat[idx : idx + horizon]
        peaks.append(float(np.max(win)))
        viol_steps.append(int(np.sum(win >= sla_thr)))
    return peaks, viol_steps


def compute_spike_metrics(config: dict[str, Any]) -> pd.DataFrame:
    """Evaluate post-spike peak latency and SLA-violation steps across all seeds/modes."""
    eval_seeds = [int(s) for s in config["train"]["eval_seeds"]]
    train_seeds = [int(s) for s in config["train"]["train_seeds"]]
    sla_thr = float(config["env"]["sla_latency_threshold"])
    baseline = load_tuned_baseline(config)

    rows: list[dict[str, Any]] = []
    for mode in ["train", "unseen"]:
        env = AutoscaleEnv(config=config, mode=mode)
        # Detect spikes per eval seed
        onsets_by_seed: dict[int, list[int]] = {}
        for es in eval_seeds:
            ep_b = run_episode(env, baseline, es)
            onsets_by_seed[es] = detect_spike_onsets(ep_b["load"])
        counts_str = ", ".join(f"seed {es}: {len(v)}" for es, v in onsets_by_seed.items())
        print(f"Spikes detected ({mode}, step >= 20): {counts_str}")

        policy_groups: list[tuple[str, list[Any]]] = [("Threshold", [baseline])]
        for name, cls, prefix in [("DQN", DQN, "dqn"), ("PPO", PPO, "ppo")]:
            models = [
                cls.load(Path("results/models") / f"{prefix}_seed{s}.zip", device="cpu")
                for s in train_seeds
                if (Path("results/models") / f"{prefix}_seed{s}.zip").exists()
            ]
            policy_groups.append((name, models))

        for name, models in policy_groups:
            all_peaks: list[float] = []
            all_viols: list[int] = []
            for m in models:
                for es in eval_seeds:
                    ep = run_episode(env, m, es)
                    p, v = _spike_window_stats(ep, onsets_by_seed[es], sla_thr)
                    all_peaks.extend(p)
                    all_viols.extend(v)
            rows.append(
                {
                    "mode": mode,
                    "policy": name,
                    "n_spikes": len(all_peaks),
                    "peak_latency_mean": float(np.mean(all_peaks)) if all_peaks else 0.0,
                    "peak_latency_std": float(np.std(all_peaks, ddof=0)) if all_peaks else 0.0,
                    "sla_steps_mean": float(np.mean(all_viols)) if all_viols else 0.0,
                    "sla_steps_std": float(np.std(all_viols, ddof=0)) if all_viols else 0.0,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv("results/logs/spike_metrics.csv", index=False)
    _append_spike_table_to_md(df)
    return df


def _append_spike_table_to_md(df: pd.DataFrame) -> None:
    """Append the Spike Metrics markdown table to results/logs/final_results.md."""
    md_path = Path("results/logs/final_results.md")
    lines = [
        "",
        "## Spike Metrics (15-step window, step >= 20)",
        "",
        "| Mode | Policy | Spikes | Peak Latency (ms) | SLA Violation Steps |",
        "| --- | --- | --- | --- | --- |",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['mode']} | {r['policy']} | {int(r['n_spikes'])} "
            f"| {r['peak_latency_mean']:.2f} +/- {r['peak_latency_std']:.2f} "
            f"| {r['sla_steps_mean']:.2f} +/- {r['sla_steps_std']:.2f} |"
        )
    lines.append("")
    existing = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
    md_path.write_text(existing + "\n".join(lines), encoding="utf-8")


def run_adaptation(config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """Record per-step trace for plotting and compute spike metrics across all seeds."""
    config = load_config(config_path)
    eval_seed = int(config["train"]["eval_seeds"][0])
    train_seeds = [int(s) for s in config["train"]["train_seeds"]]

    env = AutoscaleEnv(config=config, mode="train")
    baseline = load_tuned_baseline(config)
    dqn_model, dqn_seed = _select_best_model(DQN, "dqn", train_seeds, env, eval_seed)
    ppo_model, ppo_seed = _select_best_model(PPO, "ppo", train_seeds, env, eval_seed)

    rows: list[dict[str, Any]] = []
    for name, policy in [
        ("Threshold", baseline),
        (f"DQN (seed {dqn_seed})", dqn_model),
        (f"PPO (seed {ppo_seed})", ppo_model),
    ]:
        ep = run_episode(env, policy, eval_seed)
        for step in range(len(ep["load"])):
            rows.append(
                {
                    "policy": name.split(" ")[0],
                    "policy_label": name,
                    "step": step,
                    "load": float(ep["load"][step]),
                    "vm_count": int(ep["vm_count"][step]),
                    "latency": float(ep["latency"][step]),
                }
            )
    trace_df = pd.DataFrame(rows)
    trace_df.to_csv("results/logs/adaptation.csv", index=False)
    return compute_spike_metrics(config)


if __name__ == "__main__":
    run_adaptation()
