"""Feasibility of the held-out configs: fixed VM counts and oracle baselines."""

import json
from pathlib import Path

from src.baselines.registry import build_baseline
from src.baselines.static import StaticPolicy
from src.env.autoscale_env import load_config
from src.eval.rollout import evaluate_policy

LOG_DIR = Path("results/logs")
TUNED_DIR = LOG_DIR / "baselines_tuned"
EVAL_SEEDS = [100, 101, 102, 103, 104]
NAMES = [
    "threshold",
    "hpa_style",
    "target_tracking",
    "step_scaling",
    "scheduled",
    "predictive",
    "static",
]
LABELS = {
    "threshold": "Threshold",
    "hpa_style": "HPA-style",
    "target_tracking": "Target-tracking",
    "step_scaling": "Step-scaling",
    "scheduled": "Scheduled",
    "predictive": "Predictive",
    "static": "Static",
}


def report_config(config: dict, workload: str, slug: str) -> None:
    """Print fixed-VM curve and oracle baseline rows for one held-out config."""
    from src.agents.randomized_env import RandomizedWorkloadEnv

    factory = lambda _m: RandomizedWorkloadEnv(config=config, seed=0, mode=workload)
    print(f"\n=== {workload} ===")
    curve: list[tuple[int, float]] = []
    feasible: list[tuple[int, float, float]] = []
    for n in range(1, 21):
        df = evaluate_policy(factory, StaticPolicy(n_vms=n), EVAL_SEEDS, mode=workload)
        mean = df[df["seed"] == "mean"].iloc[0]
        sla = float(mean["sla_violation_pct"])
        cost = float(mean["avg_cost"])
        curve.append((n, sla))
        if sla < 5.0:
            feasible.append((n, cost, sla))
    print("(i) Fixed VM count:")
    if feasible:
        best = min(feasible, key=lambda x: x[1])
        print(
            f"  best N={best[0]} with SLA {best[2]:.2f}% and avg cost {best[1]:.2f}"
        )
    else:
        print("  none found (no fixed VM count keeps SLA < 5%)")
        print("  SLA %% vs N: " + ", ".join(f"{n}:{sla:.1f}" for n, sla in curve))
    print("(ii) Oracle baselines (tuned on this config itself):")
    any_feasible = bool(feasible)
    for name in NAMES:
        path = TUNED_DIR / f"{name}_{slug}_stable.json"
        params = json.loads(path.read_text(encoding="utf-8"))["params"]
        policy = build_baseline(name, params=params, config=config)
        df = evaluate_policy(factory, policy, EVAL_SEEDS, mode=workload)
        mean = df[df["seed"] == "mean"].iloc[0]
        sla = float(mean["sla_violation_pct"])
        any_feasible = any_feasible or sla < 5.0
        print(
            f"  ORACLE {LABELS[name]}: SLA {sla:.2f}%, "
            f"reward_excl {float(mean['reward_excl_scale']):.2f}, "
            f"cost {float(mean['avg_cost']):.2f}"
        )
    if not any_feasible:
        print("  NO policy reaches SLA < 5% on this config.")


def main() -> None:
    """Report feasibility for shift_a and shift_b."""
    config = load_config("configs/config.yaml")
    for workload, slug in (
        ("heldout:shift_a", "heldout_shift_a"),
        ("heldout:shift_b", "heldout_shift_b"),
    ):
        report_config(config, workload, slug)


if __name__ == "__main__":
    main()
