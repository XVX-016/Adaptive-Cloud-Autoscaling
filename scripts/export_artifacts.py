"""Export trained SB3 models, env, configs, results JSON, and plots for web."""

import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch.nn as nn
from stable_baselines3 import DQN, PPO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.model_guard import assert_full_models, print_inventory  # noqa: E402

MODELS_DIR = ROOT / "results" / "models"
LOGS_DIR = ROOT / "results" / "logs"
PLOTS_DIR = ROOT / "results" / "plots"
CONFIGS_DIR = ROOT / "configs"
SRC_ENV_DIR = ROOT / "src" / "env"

BACKEND_MODELS = ROOT / "backend" / "models"
BACKEND_CONFIG = ROOT / "backend" / "config"
BACKEND_ENV = ROOT / "backend" / "app" / "env"
FRONTEND_DATA = ROOT / "frontend" / "public" / "data"
FRONTEND_PLOTS = ROOT / "frontend" / "public" / "plots"


def _activation_name(module: nn.Module) -> str:
    """Infer activation function name from a sequential module."""
    mapping = {nn.Tanh: "tanh", nn.ReLU: "relu"}
    for layer in module.modules():
        if type(layer) in mapping:
            return mapping[type(layer)]
    return "relu"


def _pick_best_seed(algo: str) -> tuple[str, float]:
    """Return (model_stem, best_reward) for the given algo."""
    if algo in ("dqn", "ppo"):
        per_seed = LOGS_DIR / "final_results_per_seed.csv"
        best_stem, best_rew = "", float("-inf")
        with per_seed.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                is_main = row["model"].startswith(f"{algo}_seed") and "nosafety" not in row["model"]
                if row["mode"] == "train" and is_main:
                    rew = float(row["total_reward"])
                    if rew > best_rew:
                        best_rew, best_stem = rew, row["model"]
        return best_stem, best_rew

    base = algo.replace("_stable", "")
    best_stem, best_rew = "", float("-inf")
    for seed in range(5):
        stem = f"{base}_seed{seed}_stable"
        csv_path = LOGS_DIR / f"{stem}.csv"
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows and float(rows[-1]["mean_reward"]) > best_rew:
            best_rew, best_stem = float(rows[-1]["mean_reward"]), stem
    return best_stem, best_rew


def export_models() -> None:
    """Export best-seed DQN and PPO weights to NumPy .npz and JSON sidecars."""
    BACKEND_MODELS.mkdir(parents=True, exist_ok=True)
    for algo in ("dqn", "ppo", "dqn_stable", "ppo_stable"):
        stem, best_rew = _pick_best_seed(algo)
        export_policy(stem, algo, BACKEND_MODELS, best_rew)


def export_policy(stem: str, algo: str, destination: Path, best_rew: float | None = None) -> None:
    """Export a named checkpoint without copying unrelated assets."""
    destination.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / f"{stem}.zip"
    assert_full_models([model_path])
    is_ppo = algo.startswith("ppo")
    model = PPO.load(model_path, device="cpu") if is_ppo else DQN.load(model_path, device="cpu")

    arrays: dict[str, np.ndarray] = {}
    layer_sizes: list[int] = []
    if is_ppo:
        net = model.policy.mlp_extractor.policy_net
        activation = _activation_name(net)
        linears = [m for m in net.modules() if isinstance(m, nn.Linear)]
        linears.append(model.policy.action_net)
    else:
        net = model.q_net.q_net
        activation = _activation_name(net)
        linears = [m for m in net.modules() if isinstance(m, nn.Linear)]

    for idx, layer in enumerate(linears):
        arrays[f"w{idx}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"b{idx}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
        if idx == 0:
            layer_sizes.append(int(layer.in_features))
        layer_sizes.append(int(layer.out_features))

    np.savez(destination / f"{algo}.npz", **arrays)
    meta: dict[str, Any] = {
        "algo": algo,
        "type": "ppo" if is_ppo else "dqn",
        "seed_model": stem,
        "activation": activation,
        "layer_sizes": layer_sizes,
        "num_layers": len(linears),
        "num_timesteps": int(model.num_timesteps),
    }
    if best_rew is not None:
        meta["best_reward"] = best_rew
    with (destination / f"{algo}.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def copy_configs_and_env() -> None:
    """Copy configs, baseline JSONs, and self-contained env into backend/."""
    BACKEND_CONFIG.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CONFIGS_DIR / "config.yaml", BACKEND_CONFIG / "config.yaml")
    shutil.copy2(LOGS_DIR / "best_baseline.json", BACKEND_CONFIG / "best_baseline.json")

    BACKEND_ENV.mkdir(parents=True, exist_ok=True)
    for py_file in SRC_ENV_DIR.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        text = text.replace("from src.env.", "from .")
        (BACKEND_ENV / py_file.name).write_text(text, encoding="utf-8")


def _read_csv_rows(csv_path: Path) -> list[dict[str, Any]]:
    """Read a CSV file and parse scalar values into a list of dicts."""
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    parsed: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = {}
        for k, v in row.items():
            try:
                item[k] = v == "True" if v in ("True", "False") else (
                    float(v) if "." in v or "e" in v.lower() else int(v)
                )
            except ValueError:
                item[k] = v
        parsed.append(item)
    return parsed


def _csv_to_json(csv_path: Path, json_path: Path) -> None:
    """Write a CSV file as a list-of-dicts JSON file."""
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(_read_csv_rows(csv_path), f, indent=2)


RESULT_METRICS = (
    "total_reward",
    "reward_excl_scale",
    "avg_cost",
    "avg_latency",
    "sla_violation_pct",
    "scaling_actions",
    "scale_flips",
)


def _threshold_rows() -> list[dict[str, Any]]:
    """Build the single canonical Threshold row set from the comparison CSV."""
    comp_path = LOGS_DIR / "baseline_comparison.csv"
    rows: list[dict[str, Any]] = []
    if not comp_path.exists():
        return rows
    labels = {"defaults": "Threshold", "tuned": "Threshold (tuned)"}
    for row in _read_csv_rows(comp_path):
        if row["policy"] != "Threshold" or row["reward"] != "default":
            continue
        if row["mode"] not in ("train", "unseen") or row["variant"] not in labels:
            continue
        satisfied = bool(row["constraint_satisfied"])
        for metric in RESULT_METRICS:
            rows.append(
                {
                    "mode": row["mode"],
                    "policy": labels[row["variant"]],
                    "metric": metric,
                    "mean": float(row[f"{metric}_mean"]),
                    "std": float(row[f"{metric}_std"]),
                    "constraint_satisfied": satisfied,
                }
            )
    return rows


def export_results_json() -> None:
    """Export one canonical Threshold definition plus stable RL rows."""
    dropped = {"Threshold", "Threshold (tuned)", "Threshold (tuned on unseen)"}
    rows = [r for r in _read_csv_rows(LOGS_DIR / "final_results.csv") if r["policy"] not in dropped]
    stable_path = LOGS_DIR / "stable_results.csv"
    if stable_path.exists():
        stable_policies = {"DQN_stable", "PPO_stable"}
        rows += [r for r in _read_csv_rows(stable_path) if r["policy"] in stable_policies]
    rows = _threshold_rows() + rows
    with (FRONTEND_DATA / "results.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def export_frontend_assets() -> None:
    """Export results, spikes, learning curves JSON and copy plots."""
    FRONTEND_DATA.mkdir(parents=True, exist_ok=True)
    FRONTEND_PLOTS.mkdir(parents=True, exist_ok=True)

    export_results_json()
    _csv_to_json(LOGS_DIR / "spike_metrics.csv", FRONTEND_DATA / "spikes.json")
    _csv_to_json(
        LOGS_DIR / "baseline_comparison.csv", FRONTEND_DATA / "baseline_comparison.json"
    )
    _csv_to_json(LOGS_DIR / "robust_comparison_v2.csv", FRONTEND_DATA / "robust.json")

    curves: dict[str, list[dict[str, float]]] = {}
    patterns = {
        "dqn": "dqn_seed[0-4].csv",
        "ppo": "ppo_seed[0-4].csv",
        "dqn_stable": "dqn_seed[0-4]_stable.csv",
        "ppo_stable": "ppo_seed[0-4]_stable.csv",
    }
    for algo, pat in patterns.items():
        by_step: dict[int, list[float]] = {}
        for path in sorted(LOGS_DIR.glob(pat)):
            with path.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    step = int(float(row["timestep"]))
                    by_step.setdefault(step, []).append(float(row["mean_reward"]))
        curves[algo] = [
            {"timestep": s, "mean": float(np.mean(v)), "std": float(np.std(v))}
            for s, v in sorted(by_step.items())
        ]
    with (FRONTEND_DATA / "curves.json").open("w", encoding="utf-8") as f:
        json.dump(curves, f, indent=2)

    for png in PLOTS_DIR.glob("*.png"):
        shutil.copy2(png, FRONTEND_PLOTS / png.name)


def main() -> None:
    """Run all export steps."""
    print_inventory(sorted(MODELS_DIR.glob("*.zip")))
    export_models()
    copy_configs_and_env()
    export_frontend_assets()
    print("Exported models, configs, env, frontend data, and plots.")


if __name__ == "__main__":
    main()
