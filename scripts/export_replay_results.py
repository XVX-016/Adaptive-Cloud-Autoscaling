"""Export replay robustness results across traces, scale modes, and policies."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app.env.autoscale_env import AutoscaleEnv  # noqa: E402
from app.env.replay_env import ReplayAutoscaleEnv  # noqa: E402
from app.main import _run_episode, load_resources, state  # noqa: E402
from app.schemas import VALID_POLICIES  # noqa: E402
from src.eval.model_guard import (  # noqa: E402
    MIN_TIMESTEPS,
    assert_full_models,
    load_timesteps,
)

TRACES_DIR = ROOT / "frontend" / "public" / "traces"
OUT_PATH = ROOT / "frontend" / "public" / "data" / "replay_modes.json"
SCALE_MODES = ("mean", "peak", "percentile", "none")
MAX_STEPS = 500
WARMUP_STEPS = 20


def load_trace_requests(csv_path: Path, max_steps: int = MAX_STEPS) -> list[float]:
    """Load up to max_steps request counts from a trace CSV."""
    values: list[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            values.append(float(row["requests"]))
            if len(values) >= max_steps:
                break
    return values


def rollout_to_metrics(rollout: Any) -> dict[str, Any]:
    """Extract all-steps and excl-warmup metrics from a PolicyRollout."""
    vm_all = rollout.vm_count
    vm_excl = rollout.vm_count[WARMUP_STEPS:]
    s_all = rollout.summary
    s_excl = rollout.summary_excl_warmup
    return {
        "all_steps": {
            "avg_vms": round(float(np.mean(vm_all)), 2),
            "avg_cost": round(float(s_all.avg_cost), 4),
            "total_cost": round(float(s_all.total_cost), 2),
            "avg_latency": round(float(s_all.avg_latency), 4),
            "sla_violation_pct": round(float(s_all.sla_violation_pct), 2),
            "scaling_actions": int(s_all.scaling_actions),
            "scale_flips": int(s_all.scale_flips),
            "reward_excl_scale": round(float(s_all.reward_excl_scale), 2),
        },
        "excl_warmup": {
            "avg_vms": round(float(np.mean(vm_excl)), 2),
            "avg_cost": round(float(s_excl.avg_cost), 4),
            "total_cost": round(float(s_excl.total_cost), 2),
            "avg_latency": round(float(s_excl.avg_latency), 4),
            "sla_violation_pct": round(float(s_excl.sla_violation_pct), 2),
            "scaling_actions": int(s_excl.scaling_actions),
            "scale_flips": int(s_excl.scale_flips),
            "reward_excl_scale": round(float(s_excl.reward_excl_scale), 2),
        },
    }


def eval_fixed_vm(
    config: dict[str, Any], load_trace: list[float], scale_mode: str, vm_count: int
) -> dict[str, Any]:
    """Evaluate a fixed VM count (1..20) by holding vm_count constant."""
    env = ReplayAutoscaleEnv(
        config=config,
        load_trace=load_trace,
        scale_mode=scale_mode,
        warm_start=True,
    )
    env.reset(seed=None)
    # Static oracle from t=0: a fixed-size policy must have its VMs running at
    # the first step. The env has no initial-VM option, so set the active count
    # directly after reset() for StaticPolicy runs only. Pending VMs are empty
    # after reset(), and holding action 1 keeps the count constant.
    env.active_vms = vm_count

    vm_counts: list[int] = []
    costs: list[float] = []
    latencies: list[float] = []
    sla_violations: list[int] = []
    rewards_excl_scale: list[float] = []

    done = False
    while not done:
        _obs, _reward, terminated, truncated, info = env.step(1)
        done = bool(terminated or truncated)
        vm_counts.append(int(info["vm_count"]))
        costs.append(float(info["cost"]))
        latencies.append(float(info["latency"]))
        sla_violations.append(int(info["sla_violation"]))
        rewards_excl_scale.append(float(info["reward_excl_scale"]))

    def _summarize(sl: slice) -> dict[str, Any]:
        c = costs[sl]
        l = latencies[sl]
        s = sla_violations[sl]
        v = vm_counts[sl]
        r = rewards_excl_scale[sl]
        return {
            "avg_vms": round(float(np.mean(v)), 2),
            "avg_cost": round(float(np.mean(c)), 4),
            "total_cost": round(float(np.sum(c)), 2),
            "avg_latency": round(float(np.mean(l)), 4),
            "sla_violation_pct": round(float(np.mean(s) * 100.0), 2),
            "scaling_actions": 0,
            "scale_flips": 0,
            "reward_excl_scale": round(float(np.sum(r)), 2),
        }

    return {
        "best_vm_count": vm_count,
        "all_steps": _summarize(slice(None)),
        "excl_warmup": _summarize(slice(WARMUP_STEPS, None)),
    }


def find_static_best(
    config: dict[str, Any], load_trace: list[float], scale_mode: str
) -> dict[str, Any]:
    """Brute-force fixed VM count (1-20) minimising cost with SLA < 5%."""
    candidates = [
        eval_fixed_vm(config, load_trace, scale_mode, k) for k in range(1, 21)
    ]
    feasible = [
        c for c in candidates if c["all_steps"]["sla_violation_pct"] < 5.0
    ]
    if feasible:
        return min(feasible, key=lambda c: c["all_steps"]["total_cost"])
    return min(
        candidates,
        key=lambda c: (
            c["all_steps"]["sla_violation_pct"],
            c["all_steps"]["total_cost"],
        ),
    )


def check_exported_models() -> None:
    """Print each exported model's timesteps and reject smoke models."""
    print("Exported models used by the replay:")
    for meta_path in sorted((ROOT / "backend" / "models").glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        stem = str(meta["seed_model"])
        model_path = ROOT / "results" / "models" / f"{stem}.zip"
        steps = (
            int(meta["num_timesteps"])
            if "num_timesteps" in meta
            else load_timesteps(model_path)
        )
        print(f"  {meta_path.stem} <- {stem}: {steps} timesteps")
        if steps < MIN_TIMESTEPS:
            raise ValueError(
                f"{meta_path.name} was exported from a smoke model "
                f"({stem} = {steps} timesteps). Re-run training and the export."
            )
        assert_full_models([model_path])


def main() -> None:
    """Run replay evaluation across all non-synthetic traces and save JSON."""
    check_exported_models()
    load_resources()
    trace_files = sorted(
        p for p in TRACES_DIR.glob("*.csv") if p.name != "synthetic_sample.csv"
    )
    if not trace_files:
        raise FileNotFoundError(f"No non-synthetic traces found in {TRACES_DIR}")

    output: dict[str, Any] = {
        "steps": MAX_STEPS,
        "warmup_steps": WARMUP_STEPS,
        "scale_modes": list(SCALE_MODES),
        "policies": [*VALID_POLICIES, "static_best"],
        "traces": {},
    }

    for trace_path in trace_files:
        load_trace = load_trace_requests(trace_path, MAX_STEPS)
        mode_results: dict[str, Any] = {}
        for mode in SCALE_MODES:
            policy_results: dict[str, Any] = {}
            for name in VALID_POLICIES:
                env = ReplayAutoscaleEnv(
                    config=state.config,
                    load_trace=load_trace,
                    scale_mode=mode,
                    warm_start=True,
                )
                rollout = _run_episode(env, state.policies[name], seed=None)
                policy_results[name] = rollout_to_metrics(rollout)
            policy_results["static_best"] = find_static_best(
                state.config, load_trace, mode
            )
            mode_results[mode] = policy_results
        output["traces"][trace_path.stem] = {
            "filename": trace_path.name,
            "num_steps": len(load_trace),
            "modes": mode_results,
        }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
