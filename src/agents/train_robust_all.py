"""Batch runner for robust training across seeds, algorithms, and variants."""

import argparse
import time
from pathlib import Path

from src.agents.obs_variants import VARIANTS
from src.agents.train_robust import DEFAULT_TIMESTEPS, ALGOS, robust_tag, train_robust
from src.env.autoscale_env import load_config


def run_robust_all(
    algos: list[str],
    variants: list[str],
    seeds: list[int],
    timesteps: int = DEFAULT_TIMESTEPS,
    out_dir: str | Path = "results",
    config_path: str = "configs/config.yaml",
    fixed_workload: bool = False,
) -> list[Path]:
    """Train every requested run, skipping models that already exist."""
    if fixed_workload:
        variants = ["base"]
    trained: list[Path] = []
    total_start = time.perf_counter()
    for algo in algos:
        for variant in variants:
            for seed in seeds:
                tag = robust_tag(
                    algo, seed, variant, fixed_workload=fixed_workload
                )
                model_path = Path(out_dir) / "models" / f"{tag}.zip"
                if model_path.exists():
                    print(f"[SKIP] {tag}: {model_path} already exists")
                    continue
                start = time.perf_counter()
                path = train_robust(
                    algo=algo,
                    variant=variant,
                    seed=seed,
                    timesteps=timesteps,
                    out_dir=out_dir,
                    config_path=config_path,
                    fixed_workload=fixed_workload,
                )
                elapsed = time.perf_counter() - start
                rate = timesteps / max(1e-9, elapsed)
                print(
                    f"[DONE] {tag} in {elapsed:.1f}s "
                    f"({rate:.0f} steps/s) -> {path}"
                )
                trained.append(path)
    total = time.perf_counter() - total_start
    print(f"[TOTAL] {len(trained)} run(s) in {total:.1f}s")
    return trained


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for batch robust training."""
    parser = argparse.ArgumentParser(description="Run robust training seeds.")
    parser.add_argument("--algo", choices=[*ALGOS, "all"], default="all")
    parser.add_argument("--variant", choices=[*VARIANTS, "all"], default="all")
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None, help="Default: config train_seeds."
    )
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--fixed-workload", action="store_true")
    return parser.parse_args()


def main() -> None:
    """CLI entry point for batch robust training."""
    args = parse_args()
    config = load_config("configs/config.yaml")
    seeds = (
        [int(s) for s in args.seeds]
        if args.seeds is not None
        else [int(s) for s in config["train"]["train_seeds"]]
    )
    algos = list(ALGOS) if args.algo == "all" else [args.algo]
    variants = list(VARIANTS) if args.variant == "all" else [args.variant]
    run_robust_all(
        algos=algos,
        variants=variants,
        seeds=seeds,
        timesteps=args.timesteps,
        out_dir=args.out_dir,
        fixed_workload=args.fixed_workload,
    )


if __name__ == "__main__":
    main()
