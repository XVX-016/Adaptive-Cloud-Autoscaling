"""Time-of-day VM demand profile fitted on the tuning seeds."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.env.autoscale_env import AutoscaleEnv, load_config

PROFILE_DIR = Path("results/logs/profiles")


def lead_bin(
    time_of_day: float, lead_steps: int, cycle_period: int, n_bins: int
) -> int:
    """Return the profile bin reached lead_steps after the observed time of day."""
    shift = float(lead_steps) / max(1, int(cycle_period))
    shifted = (float(time_of_day) + shift) % 1.0
    return min(int(n_bins) - 1, int(shifted * int(n_bins)))


def profile_path(mode: str = "train") -> Path:
    """Return the default profile JSON path for a workload mode."""
    return PROFILE_DIR / f"{mode}.json"


def fit_profile(
    config: dict[str, Any],
    seeds: list[int],
    mode: str = "train",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fit a per-bin VM profile on tuning seeds and save it as JSON.

    The workload is rolled with action 1 (hold) and the load from info is
    converted to required VMs: ceil(load / (vm_capacity * target_util)).
    Only tuning seeds are allowed. Evaluation seeds raise AssertionError.
    """
    train_cfg = config.get("train", {})
    eval_seeds = {int(s) for s in train_cfg.get("eval_seeds", [])}
    tune_seeds = {int(s) for s in train_cfg.get("train_seeds", [])}
    use_seeds = [int(s) for s in seeds]

    assert use_seeds, "fit_profile needs at least one tuning seed"
    assert set(use_seeds).isdisjoint(eval_seeds), (
        f"fit_profile must not touch evaluation seeds: {sorted(eval_seeds)}"
    )
    assert set(use_seeds) <= tune_seeds, (
        f"Profile seeds must be tuning seeds {sorted(tune_seeds)}"
    )

    prof_cfg = config["baselines"]["profile"]
    n_bins = max(1, int(prof_cfg["n_bins"]))
    target_util = float(prof_cfg["target_util"])
    percentiles = [int(p) for p in prof_cfg["percentiles"]]
    default_pct = int(prof_cfg.get("percentile", 90))

    env = AutoscaleEnv(config=config, mode=mode)
    cycle_period = int(env.workload.cycle_period)
    vm_capacity = float(env.vm_capacity)
    capacity_per_util = max(1e-6, vm_capacity * target_util)

    required: list[list[float]] = [[] for _ in range(n_bins)]
    loads: list[list[float]] = [[] for _ in range(n_bins)]

    for seed in use_seeds:
        env.reset(seed=seed)
        for t in range(env.episode_len):
            _, _, _, _, info = env.step(1)
            load = float(info["load"])
            req_vms = math.ceil(load / capacity_per_util)
            bin_idx = lead_bin(
                ((t % cycle_period) / cycle_period), 0, cycle_period, n_bins
            )
            required[bin_idx].append(float(req_vms))
            loads[bin_idx].append(load)

    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        vals = np.asarray(required[b], dtype=np.float64)
        bin_loads = np.asarray(loads[b], dtype=np.float64)
        if vals.size == 0:
            pct_map = {f"p{p}": 0.0 for p in percentiles}
            load_mean = 0.0
        else:
            pct_map = {
                f"p{p}": float(np.percentile(vals, p)) for p in percentiles
            }
            load_mean = float(np.mean(bin_loads))
        bins.append(
            {
                "bin": b,
                "time_of_day": (b + 0.5) / n_bins,
                "required_vms": pct_map,
                "load_mean": load_mean,
                "samples": int(vals.size),
            }
        )

    profile: dict[str, Any] = {
        "mode": mode,
        "n_bins": n_bins,
        "cycle_period": cycle_period,
        "target_util": target_util,
        "vm_capacity": vm_capacity,
        "percentile": default_pct,
        "percentiles": percentiles,
        "tuning_seeds": use_seeds,
        "bins": bins,
    }

    out_path = Path(output_path) if output_path is not None else profile_path(mode)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


def load_profile(
    config: dict[str, Any] | None = None, mode: str = "train"
) -> dict[str, Any]:
    """Load a fitted profile JSON for the given mode (default: train)."""
    _ = config
    path = profile_path(mode)
    if not path.exists():
        raise FileNotFoundError(
            f"Profile not found at '{path}'. Run: python -m src.baselines.profile"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    """Fit and save the default train profile on the tuning seeds."""
    config = load_config("configs/config.yaml")
    seeds = [int(s) for s in config["train"]["train_seeds"]]
    profile = fit_profile(config, seeds, mode="train")
    print(
        f"Saved {profile_path('train')} "
        f"({profile['n_bins']} bins, seeds {profile['tuning_seeds']})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit time-of-day VM profile.")
    parser.add_argument("--mode", choices=["train", "unseen"], default="train")
    args = parser.parse_args()
    cfg = load_config("configs/config.yaml")
    fit_profile(cfg, [int(s) for s in cfg["train"]["train_seeds"]], mode=args.mode)
