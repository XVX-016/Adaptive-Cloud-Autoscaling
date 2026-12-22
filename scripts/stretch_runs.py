"""Print the stretch plan by default. --run executes long user-owned CPU jobs."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from src.eval.lagrangian_tune import GRID, TRAIN_SEEDS, select_eta
from src.eval.model_guard import assert_full_models
from src.eval.robust_eval import ROBUST_STEPS

MODELS = Path("results/models")
LOGS = Path("results/logs")


def invoke(module: str, args: str, execute: bool) -> None:
    """Print a reproducible command and optionally run it with the current Python."""
    print(f"python -m {module} {args}", flush=True)
    if execute:
        start = time.perf_counter()
        subprocess.run([sys.executable, "-m", module, *args.split()], check=True)
        print(f"Elapsed {time.perf_counter() - start:.1f} s", flush=True)


def ppo(tag: str, eta: str, seeds: list[int], execute: bool) -> None:
    """Train missing models one at a time, validating completed jobs on restart."""
    for seed in seeds:
        path = MODELS / f"ppo_seed{seed}_lagrangian_{tag}.zip"
        if execute and path.exists():
            assert_full_models([path], min_timesteps=ROBUST_STEPS)
            meta = json.loads(path.with_suffix(".json").read_text())
            if (meta["variant"], meta["seed"], meta["lambda_lr"], meta["lambda_max"],
                    meta["workload"]) != ("plus", seed, int(eta), 100, "randomized"):
                raise ValueError(f"Unexpected metadata for {path}")
            continue
        invoke("src.agents.train_lagrangian",
               f"--seeds {seed} --tag {tag} --lambda-lr {eta} --lambda-max 100 "
               f"--timesteps {ROBUST_STEPS} --variant plus", execute)


def selected_rate() -> str:
    """Print selection evidence and preserve copies of the chosen multiplier logs."""
    tuning = LOGS / "lagrangian_tuning.csv"
    print(tuning.read_text())
    eta, reason = select_eta(pd.read_csv(tuning, float_precision="round_trip"))
    print(f"eta={eta}, {reason}")
    dest = Path("results/selected_lambda") / f"eta{eta}"
    dest.mkdir(parents=True, exist_ok=True)
    for seed in TRAIN_SEEDS:
        model = MODELS / f"ppo_seed{seed}_lagrangian_eta{eta}.json"
        log = LOGS / Path(json.loads(model.read_text())["lambda_log"]).name
        copy = dest / log.name
        if not copy.exists():
            shutil.copyfile(log, copy)
        if copy.read_bytes() != log.read_bytes():
            raise ValueError(f"Conflicting archived log {copy}")
        print(log, *log.read_text().splitlines()[-10:], sep="\n")
    return str(eta)


def record_results(path: Path) -> None:
    """Append the frozen criteria after a complete five-seed comparison."""
    df = pd.read_csv(path, float_precision="round_trip")
    groups = {mode: df[df["mode"] == mode] for mode in ("train", "unseen", "shift_a", "shift_b")}
    for group in groups.values():
        if sorted(group.model_seed) != list(range(5)) or group.isna().any().any():
            raise ValueError("Incomplete comparison")
    train = int((groups["train"].sla_violation_pct < 5).sum())
    unseen = groups["unseen"]
    count = int((unseen.sla_violation_pct < 5).sum())
    reward = unseen.reward_excl_scale.mean()
    control = pd.read_csv(LOGS / "robust_comparison_v2.csv")
    cost = control[(control.policy == "PPO_rand_plus") & (control["mode"] == "unseen")].avg_cost_mean.item()
    a = "met" if train == 5 else "not met"
    b = "met" if count >= 4 and reward >= -4057.60 else "not met"
    section = f"""## Results 3 - Lagrangian PPO

- (a) {a}. Train SLA below 5% for {train}/5 seeds.
- (b) {b}. Unseen SLA below 5% for {count}/5 seeds. Mean reward excluding scaling was {reward:.6f}.
- (c) Report only. Mean SLA violations were {groups['shift_a'].sla_violation_pct.mean():.6f}% on shift_a and {groups['shift_b'].sla_violation_pct.mean():.6f}% on shift_b.
- Secondary unseen cost averaged {unseen.avg_cost.mean():.6f} versus {cost:.6f} for PPO_rand_plus.
- The constraint applies to the average SLA fraction and remains soft.
"""
    print(section)
    plan = Path("docs/EXPERIMENT_PLAN.md")
    existing = plan.read_text(encoding="utf8")
    if "## Results 3" not in existing:
        with plan.open("a", encoding="utf8") as stream:
            stream.write("\n" + section)
    elif section not in existing:
        raise ValueError("Existing Results 3 differs from computed results")


def main() -> None:
    """Run independent phases with explicit opt-in for long training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--phase", choices=["ppo", "dqn", "all"], default="all")
    args = parser.parse_args()
    if args.phase != "dqn":
        for tag in GRID:
            ppo(tag, tag[3:], TRAIN_SEEDS, args.run)
        if not args.run or not (LOGS / "lagrangian_tuning.csv").exists():
            invoke("src.eval.lagrangian_tune", "", args.run)
        eta = selected_rate() if args.run else "$eta"
        ppo("final", eta, list(range(5)), args.run)
        comparison = LOGS / "lagrangian_comparison.csv"
        if not args.run or not comparison.exists():
            invoke("src.eval.lagrangian_eval", "", args.run)
        invoke("scripts.make_report_tables", "", args.run)
        if args.run:
            record_results(comparison)
            print(Path("docs/report_tables.md").read_text(encoding="utf8").split("## Table 6")[-1])
    if args.phase != "ppo":
        for variant in ("base", "no_time", "plus", "fixed"):
            flags = "--fixed-workload --seeds 0" if variant == "fixed" else f"--variant {variant} --seeds"
            invoke("src.agents.train_robust_all",
                   f"--algo dqn {flags} 1 2 3 4 --timesteps {ROBUST_STEPS}", args.run)
        if not args.run or not (LOGS / "robust_comparison_dqn.csv").exists():
            invoke("src.eval.dqn_robust_eval", "", args.run)
        invoke("scripts.make_report_tables", "", args.run)
        if args.run:
            print(Path("docs/report_tables.md").read_text(encoding="utf8").split("## Table 7")[-1])


if __name__ == "__main__":
    main()
