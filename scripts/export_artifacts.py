"""Export trained SB3 models, env, configs, results JSON, and plots for web."""

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch.nn as nn
from stable_baselines3 import DQN, PPO

ROOT = Path(__file__).resolve().parent.parent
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
    for layer in module.modules():
        if isinstance(layer, nn.Tanh):
            return "tanh"
        if isinstance(layer, nn.ReLU):
            return "relu"
    return "relu"


def _pick_best_seed(algo: str) -> tuple[str, float]:
    """Return (model_stem, best_reward) for the given algo."""
    if algo in ("dqn", "ppo"):
        per_seed = LOGS_DIR / "final_results_per_seed.csv"
        best_stem, best_rew = "", float("-inf")
        with per_seed.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["mode"] == "train" and row["model"].startswith(f"{algo}_seed"):
                    if "nosafety" in row["model"]:
                        continue
                    rew = float(row["total_reward"])
                    if rew > best_rew:
                        best_rew = rew
                        best_stem = row["model"]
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
        if rows:
            rew = float(rows[-1]["mean_reward"])
            if rew > best_rew:
                best_rew = rew
                best_stem = stem
    return best_stem, best_rew


def export_models() -> None:
    """Export best-seed DQN and PPO weights to NumPy .npz and JSON sidecars."""
    BACKEND_MODELS.mkdir(parents=True, exist_ok=True)
    for algo in ("dqn", "ppo", "dqn_stable", "ppo_stable"):
        stem, best_rew = _pick_best_seed(algo)
        model_path = MODELS_DIR / f"{stem}.zip"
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

        np.savez(BACKEND_MODELS / f"{algo}.npz", **arrays)
        meta: dict[str, Any] = {
            "algo": algo,
            "type": "ppo" if is_ppo else "dqn",
            "seed_model": stem,
            "best_reward": best_rew,
            "activation": activation,
            "layer_sizes": layer_sizes,
            "num_layers": len(linears),
        }
        with (BACKEND_MODELS / f"{algo}.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


def copy_configs_and_env() -> None:
    """Copy configs, baseline JSONs, and self-contained env into backend/."""
    BACKEND_CONFIG.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CONFIGS_DIR / "config.yaml", BACKEND_CONFIG / "config.yaml")
    for name in ("best_baseline.json", "best_baseline_stable.json"):
        shutil.copy2(LOGS_DIR / name, BACKEND_CONFIG / name)

    BACKEND_ENV.mkdir(parents=True, exist_ok=True)
    for py_file in SRC_ENV_DIR.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        text = text.replace("from src.env.", "from .")
        (BACKEND_ENV / py_file.name).write_text(text, encoding="utf-8")


def _csv_to_json(csv_path: Path, json_path: Path) -> None:
    """Convert a CSV file to a list-of-dicts JSON file."""
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    parsed: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = {}
        for k, v in row.items():
            if v in ("True", "False"):
                item[k] = v == "True"
            else:
                try:
                    item[k] = float(v) if "." in v or "e" in v.lower() else int(v)
                except ValueError:
                    item[k] = v
        parsed.append(item)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(parsed, f, indent=2)


def export_frontend_assets() -> None:
    """Export results, spikes, learning curves JSON and copy plots."""
    FRONTEND_DATA.mkdir(parents=True, exist_ok=True)
    FRONTEND_PLOTS.mkdir(parents=True, exist_ok=True)

    _csv_to_json(LOGS_DIR / "final_results.csv", FRONTEND_DATA / "results.json")
    _csv_to_json(LOGS_DIR / "spike_metrics.csv", FRONTEND_DATA / "spikes.json")

    curves: dict[str, list[dict[str, float]]] = {}
    patterns = {
        "dqn": "dqn_seed[0-9].csv",
        "ppo": "ppo_seed[0-9].csv",
        "dqn_stable": "dqn_seed[0-9]_stable.csv",
        "ppo_stable": "ppo_seed[0-9]_stable.csv",
    }
    for algo, pat in patterns.items():
        by_step: dict[int, list[float]] = {}
        for path in sorted(LOGS_DIR.glob(pat)):
            with path.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    step = int(float(row["timestep"]))
                    by_step.setdefault(step, []).append(float(row["mean_reward"]))
        curves[algo] = [
            {
                "timestep": step,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
            }
            for step, vals in sorted(by_step.items())
        ]
    with (FRONTEND_DATA / "curves.json").open("w", encoding="utf-8") as f:
        json.dump(curves, f, indent=2)

    for png in PLOTS_DIR.glob("*.png"):
        shutil.copy2(png, FRONTEND_PLOTS / png.name)


def main() -> None:
    """Run all export steps."""
    export_models()
    copy_configs_and_env()
    export_frontend_assets()
    print("Exported models, configs, env, frontend data, and plots.")


if __name__ == "__main__":
    main()
