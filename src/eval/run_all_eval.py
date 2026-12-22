"""Run the complete evaluation, spike adaptation, and plotting pipeline."""

from src.eval.adaptation import run_adaptation
from src.eval.full_eval import run_full_eval
from src.eval.plots import generate_all_plots


def main() -> None:
    """Execute full_eval, adaptation, and plots in order with a short summary."""
    from src.eval.seed_study import custom_study

    if custom_study("standard", "ppo", "dqn"):
        return
    print("=== Step 1: Full Evaluation ===")
    run_full_eval()

    print("=== Step 2: Spike Adaptation ===")
    run_adaptation()

    print("=== Step 3: Generating Plots ===")
    plot_paths = generate_all_plots()
    print("Generated plots:")
    for p in plot_paths:
        print(f"  - {p.as_posix()}")

    print("Evaluation pipeline complete.")


if __name__ == "__main__":
    main()
