"""Print task-28 diagnostics: workload ranges and the Scheduled unseen check."""

import math
import tempfile
from pathlib import Path

from src.baselines.profile import fit_profile
from src.baselines.registry import build_baseline
from src.env.autoscale_env import AutoscaleEnv, load_config
from src.eval.rollout import run_episode

PARAMS = (
    "base_rate",
    "cycle_amplitude",
    "cycle_period",
    "spike_prob",
    "spike_magnitude",
    "spike_duration",
)


def print_workloads(config: dict) -> None:
    """Print train, unseen, randomised-range and held-out workload values."""
    wl = config["workload"]
    unseen = {
        "base_rate": wl["base_rate"],
        "cycle_amplitude": wl["unseen_cycle_amplitude"],
        "cycle_period": wl["unseen_cycle_period"],
        "spike_prob": wl["unseen_spike_prob"],
        "spike_magnitude": wl["unseen_spike_magnitude"],
        "spike_duration": wl["unseen_spike_duration"],
    }
    print("Workload parameters (train vs unseen vs randomised_train range):")
    for name in PARAMS:
        low, high = config["randomized_train"][name]
        print(
            f"  {name:16s} train={wl[name]!s:>7s}  unseen={unseen[name]!s:>7s}"
            f"  range=[{low}, {high}]"
        )
    print("Held-out configs (fixed, outside the ranges):")
    for name, values in config["heldout"].items():
        printed = ", ".join(f"{k}={values[k]}" for k in PARAMS)
        print(f"  {name}: {printed}")


def main() -> None:
    """Run the workload printout and the Scheduled unseen diagnostic."""
    config = load_config("configs/config.yaml")
    print_workloads(config)

    seeds = [int(s) for s in config["train"]["train_seeds"]]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "train_profile.json"
        profile = fit_profile(config, seeds, mode="train", output_path=path)
    policy = build_baseline("scheduled", config=config, profile=profile)

    env = AutoscaleEnv(config=config, mode="unseen")
    episode = run_episode(env, policy, seed=100)

    vm_capacity = float(config["env"]["vm_capacity"])
    cap = vm_capacity * 0.7
    required = [math.ceil(float(load) / cap) for load in episode["load"]]
    covered = [int(vm) >= req for vm, req in zip(episode["vm_count"], required)]
    fraction = float(sum(covered) / len(covered))
    mean_vms = float(episode["avg_vm_count"])

    print("\nScheduled (tuned on train) on unseen seed 100:")
    print(f"  steps with active_vms >= required_vms: {fraction:.3f}")
    print(f"  mean active VM count: {mean_vms:.2f}")
    if fraction >= 0.95:
        verdict = "YES - calendar over-provisioning: the profile keeps VMs above required nearly always"
    elif fraction >= 0.80:
        verdict = "PARTLY - mostly calendar over-provisioning, with regular shortfalls"
    else:
        verdict = "NO - the profile does not keep VMs above required; it under-provisions"
    print(f"  verdict: {verdict}")


if __name__ == "__main__":
    main()
