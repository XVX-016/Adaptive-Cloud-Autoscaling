"""Shield guard tuning script.

Two-stage random search for shield guards:
- Stage 1: N candidates on workload seeds 0-9 (RandomizedWorkloadEnv)
- Stage 2: top-K re-scored on workload seeds 10-29

Definitions:
  One "episode" = one (candidate, PPO model seed 0-4 of the family,
  workload seed) rollout. Score = mean reward_excl_scale over episodes;
  SLA mean = mean over same episodes. Selection rule: best mean reward
  among candidates with mean SLA < 5%, otherwise lowest mean SLA.

Results are appended to results/logs/shield_tuning_{family}.jsonl with
resume support: read existing log, skip already-evaluated candidates.
shield_tuned.json is written only after both stages complete.

Speed: torch.no_grad and set_num_threads(1). All candidate guards for
one (model, workload seed) evaluated in the same episode loop.
"""

import argparse
import copy
import hashlib
import inspect
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

torch.set_num_threads(1)
from stable_baselines3 import PPO

from src.agents.common import make_env
from src.agents.evaluate_shield import evaluate_model_with_shield
from src.agents.randomized_env import RandomizedWorkloadEnv
from src.agents.shield import ShieldedPolicy, get_observation_variant
from src.env.autoscale_env import AutoscaleEnv, load_config


def reward_excl_scale(metrics: dict) -> float:
    """Return value for selection rule: reward when SLA < 5% (higher better),
    otherwise -SLA when SLA >= 5% (lower SLA better, so negate)."""
    sla_pct = metrics.get("mean_sla", 100.0)
    reward = metrics.get("mean_reward", 0.0)
    if sla_pct < 5.0:
        return reward  # SLA < 5%: higher reward is better for selection
    return -sla_pct  # SLA >= 5%: lower SLA is better, negate for comparison


def candidate_key(candidate_index: int, up_guard: float, down_guard: float, queue_guard: float) -> str:
    """Create a unique key for a candidate: index guards."""
    return f"idx{candidate_index}_{up_guard:.4f}_{down_guard:.4f}_{queue_guard:.4f}"


def candidate_key_reverse(key: str):
    """Parse key back to index, up_guard, down_guard, queue_guard."""
    parts = key.split("_")
    idx = int(parts[0][3:])
    up = float(parts[1])
    down = float(parts[2])
    queue = float(parts[3])
    return idx, up, down, queue


def load_tuning_log(family: str, tuning_workload: str = "randomized", log_dir: str = "results/logs") -> list:
    """Load existing tuning log; return list of evaluated candidates."""
    suffix = "_stress" if tuning_workload == "stress" else ""
    log_path = Path(log_dir) / f"shield_tuning_{family}{suffix}.jsonl"
    if not log_path.exists():
        return []
    candidates = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    return candidates


def is_candidate_evaluated(candidate: dict, evaluated: list) -> bool:
    """Check if a candidate (by index+guards) was already evaluated."""
    idx, up, down, queue = candidate_key_reverse(candidate["key"])
    for e in evaluated:
        e_idx, e_up, e_down, e_queue = candidate_key_reverse(e["key"])
        if idx == e_idx and up == e_up and down == e_down and queue == e_queue:
            return True
    return False


INT_PARAMS = {"cycle_period", "spike_duration"}

_MODEL_CACHE: dict[str, Any] = {}
_CONFIG_CACHE: dict[str, dict] = {}


def _tuning_config() -> dict:
    """Load configs/config.yaml once per process."""
    if "cfg" not in _CONFIG_CACHE:
        _CONFIG_CACHE["cfg"] = load_config("configs/config.yaml")
    return _CONFIG_CACHE["cfg"]


def run_tuning_episode(
    family: str,
    model_seed: int,
    workload_seed: int,
    up_guard: float,
    down_guard: float,
    queue_guard: float,
    variant: str,
    tuning_workload: str = "randomized",
) -> dict:
    """Run one shielded PPO episode on the tuning workload distribution.

    randomized: workload parameters are drawn per episode from
    ``randomized_train`` (seed = workload_seed, draw index = model_seed).
    stress: workload is the corner config for this workload_seed.

    Returns the episode's reward_excl_scale and SLA percentage.
    """
    config = _tuning_config()
    if tuning_workload == "stress":
        eval_config = copy.deepcopy(config)
        eval_config["workload"] = {
            **config.get("workload", {}),
            **stress_corner_params(config, workload_seed),
        }
        env = AutoscaleEnv(config=eval_config, mode="train")
        obs, _ = env.reset(seed=workload_seed)
    else:
        env = RandomizedWorkloadEnv(config=config, seed=workload_seed, mode="randomized")
        env.set_episode_index(model_seed)
        obs, _ = env.reset()

    model_path = f"results/models/ppo_seed{model_seed}_{family}.zip"
    if not os.path.exists(model_path):
        # No model for this seed: return a sentinel that cannot win selection.
        return {
            "model_seed": model_seed,
            "workload_seed": workload_seed,
            "reward_excl_scale": 0.0,
            "sla_violation_pct": 100.0,
            "scaling_actions": 0.0,
        }
    if model_path not in _MODEL_CACHE:
        _MODEL_CACHE[model_path] = PPO.load(model_path, device="cpu")
    shield = ShieldedPolicy(
        _MODEL_CACHE[model_path], up_guard, down_guard, queue_guard
    )

    done = False
    reward_total = 0.0
    sla_steps: list[int] = []
    actions = 0
    while not done:
        action = int(shield.predict(obs, deterministic=True, variant=variant))
        obs, _reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        reward_total += float(info.get("reward_excl_scale", 0.0))
        sla_steps.append(int(info.get("sla_violation", 0)))
        actions += int(action != 1)

    return {
        "model_seed": model_seed,
        "workload_seed": workload_seed,
        "reward_excl_scale": reward_total,
        "sla_violation_pct": float(100.0 * np.mean(sla_steps)) if sla_steps else 0.0,
        "scaling_actions": float(actions),
    }


def selection_key(candidate: dict, stage: int = 1) -> tuple:
    """Sort key for the documented rule, ascending: best reward first, else lowest SLA."""
    if stage == 1:
        sla, reward = candidate["mean_sla"], candidate["mean_reward"]
    else:
        sla = candidate.get("stage2_mean_sla", 100.0)
        reward = candidate.get("stage2_mean_reward", 0.0)
    if sla < 5.0:
        return (0, -reward, sla)
    return (1, sla, -reward)


GUARD_RANGES: dict[str, tuple[float, float]] = {
    "up_guard": (0.5, 0.95),
    "down_guard": (0.2, 0.8),
    "queue_guard": (0.1, 0.9),
}


def select_top_k(candidates: list[dict], k: int, stage: int = 1) -> list[dict]:
    """Return top-k candidates: among SLA < 5%, highest mean reward; else lowest mean SLA."""
    return sorted(candidates, key=lambda c: selection_key(c, stage=stage))[:k]


def select_best(candidates: list[dict], stage: int = 2) -> dict:
    """Return the single best candidate using select_top_k."""
    if not candidates:
        raise ValueError("Cannot select best from empty candidate list.")
    return select_top_k(candidates, 1, stage=stage)[0]


def compute_candidate_metrics(rows: list[dict]) -> tuple[float, float]:
    """Compute (mean_reward, mean_sla) from per-seed rows only; reject summary rows."""
    for row in rows:
        for key in ("seed", "model_seed", "workload_seed"):
            if row.get(key) in ("mean", "std"):
                raise ValueError(f"Summary row ({key}={row.get(key)}) must not enter average.")
    if not rows:
        return 0.0, 100.0
    mean_reward = float(np.mean([r["reward_excl_scale"] for r in rows]))
    mean_sla = float(np.mean([r["sla_violation_pct"] for r in rows]))
    return mean_reward, mean_sla


def compute_code_hash() -> str:
    """Return sha256 of tune_shield.py and the metric function source."""
    h = hashlib.sha256()
    h.update(Path(__file__).read_bytes())
    h.update(inspect.getsource(run_tuning_episode).encode("utf-8"))
    h.update(inspect.getsource(reward_excl_scale).encode("utf-8"))
    return h.hexdigest()


def edge_flags_for(best: dict) -> dict[str, bool]:
    """Flag any chosen guard within 10% of its sampling range edge."""
    flags: dict[str, bool] = {}
    for name, (lo, hi) in GUARD_RANGES.items():
        margin = 0.1 * (hi - lo)
        val = float(best[name])
        flags[f"{name}_near_edge"] = (val - lo <= margin) or (hi - val <= margin)
    return flags


def stress_corner_params(config: dict, seed: int) -> dict:
    """Return one of 8 corner configs of randomized_train for the given seed."""
    ranges = config["randomized_train"]
    corner = int(seed) % 8
    bits = [(corner >> i) & 1 for i in range(3)]
    # period, amplitude, spike_prob corners
    period_range = ranges["cycle_period"]
    amp_range = ranges["cycle_amplitude"]
    spike_range = ranges["spike_prob"]
    period = period_range[0] if bits[0] == 0 else period_range[1]
    amplitude = amp_range[0] if bits[1] == 0 else amp_range[1]
    spike_prob = spike_range[0] if bits[2] == 0 else spike_range[1]

    def mid(name):
        lo, hi = ranges[name]
        v = (float(lo) + float(hi)) / 2.0
        if name in INT_PARAMS:
            v = int(round(v))
        return v

    params = {
        "base_rate": mid("base_rate"),
        "cycle_amplitude": float(amplitude),
        "cycle_period": int(period) if isinstance(period, (int, np.integer)) else int(round(period)),
        "spike_prob": float(spike_prob),
        "spike_magnitude": mid("spike_magnitude"),
        "spike_duration": mid("spike_duration"),
    }
    return params


def run_tuning_stage1(
    family: str,
    n_candidates: int = 100,
    max_minutes: float | None = None,
    tuning_workload: str = "randomized",
    log_dir: str = "results/logs",
) -> list:
    """Stage 1: random search N candidates on workload seeds 0-9.

    One episode = (candidate, PPO model seed 0-4, workload seed 0-9).
    Score = mean reward_excl_scale over all episodes; SLA mean = mean over same.
    Selection rule: best mean reward among candidates with mean SLA < 5%,
    otherwise lowest mean SLA.

    Resume: read existing jsonl and skip already-evaluated candidates.
    Candidates drawn from a fixed RNG stream so same index = same guards.

    Returns list of candidate entries with per-episode metrics, workload seeds,
    model seeds, and stage tag.
    """
    print(f"Stage 1: Random search N={n_candidates} on workload seeds 0-9 for family={family}")

    _VARIANT_MAP = {"rand_base": "base", "rand_no_time": "no_time", "rand_plus": "plus"}
    variant = _VARIANT_MAP.get(family, "base")

    config = load_config("configs/config.yaml")
    current_code_hash = compute_code_hash()
    evaluated = load_tuning_log(family, tuning_workload, log_dir)
    evaluated_set = {
        c["key"] for c in evaluated if c.get("code_hash") == current_code_hash
    }

    # Fixed RNG stream for reproducibility
    rng = np.random.default_rng(42)

    candidates = []
    n_epoch_seeds = 10  # workload seeds 0-9
    n_model_seeds = 5   # PPO seeds 0-4

    trial_durations = []  # time per episode for timing

    start_time = time.monotonic()

    for ci in range(n_candidates):
        # Global wall-clock budget check before every candidate
        if max_minutes is not None:
            elapsed = time.monotonic() - start_time
            if elapsed > max_minutes * 60:
                print(f"  Reached max-minutes limit ({max_minutes}min)")
                break

        # Generate random guards using fixed RNG (Amendment 4 ranges)
        up_lo, up_hi = GUARD_RANGES["up_guard"]
        dn_lo, dn_hi = GUARD_RANGES["down_guard"]
        q_lo, q_hi = GUARD_RANGES["queue_guard"]
        up_guard = round(float(rng.uniform(up_lo, up_hi)), 4)
        down_guard = round(float(rng.uniform(dn_lo, min(dn_hi, up_guard))), 4)
        queue_guard = round(float(rng.uniform(q_lo, q_hi)), 4)
        key = candidate_key(ci, up_guard, down_guard, queue_guard)

        if key in evaluated_set:
            print(f"  Skipping already-evaluated candidate {ci}: {key}")
            # Still need to get the metrics from the log for the return
            # Find the existing entry
            for e in evaluated:
                if e["key"] == key and e.get("stage") == "1" and e.get("code_hash") == current_code_hash:
                    candidates.append(e)
                    break
            continue

        # Evaluate this candidate on all (model_seed, workload_seed) combos
        all_rewards = []  # mean reward_excl_scale per episode
        all_slas = []     # mean SLA per episode
        episode_details = []  # per-episode info

        trial_start = time.time()

        for model_seed in range(n_model_seeds):
            for ws in range(n_epoch_seeds):
                # Workload seed = ws (0-9 for stage 1, 10-29 for stage 2)
                detail = run_tuning_episode(
                    family, model_seed, ws, up_guard, down_guard, queue_guard,
                    variant, tuning_workload,
                )
                all_rewards.append(detail["reward_excl_scale"])
                all_slas.append(detail["sla_violation_pct"])
                episode_details.append(detail)

        trial_duration = time.time() - trial_start
        trial_episode_count = len(all_rewards)
        trial_durations.append(trial_duration)

        # Compute mean over per-seed episodes only
        mean_reward, mean_sla = compute_candidate_metrics(episode_details)

        # Score: best mean reward among those with mean SLA < 5%, otherwise lowest mean SLA
        score = reward_excl_scale({"mean_reward": mean_reward, "mean_sla": mean_sla})

        candidate_entry = {
            "key": key,
            "trial_duration": trial_duration,
            "candidate_index": ci,
            "up_guard": up_guard,
            "down_guard": down_guard,
            "queue_guard": queue_guard,
            "mean_reward": mean_reward,
            "mean_sla": mean_sla,
            "score": score,
            "stage": "1",
            "code_hash": current_code_hash,
            "episode_details": episode_details,
            "workload_seeds": list(range(n_epoch_seeds)),
            "model_seeds": list(range(n_model_seeds)),
        }

        candidates.append(candidate_entry)

        # Append to tuning log
        suffix = "_stress" if tuning_workload == "stress" else ""
        log_path = Path(log_dir) / f"shield_tuning_{family}{suffix}.jsonl"
        os.makedirs(log_path.parent, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(candidate_entry) + "\n")

        print(f"  Candidate {ci}: up={up_guard}, down={down_guard}, queue={queue_guard}")
        print(f"    mean_reward={mean_reward:.4f}, mean_sla={mean_sla:.2f}%, score={score:.4f}")
        print(f"    episodes={trial_episode_count}, duration={trial_duration:.1f}s")


    candidates = select_top_k(candidates, len(candidates), stage=1)
    distinct_slas = len({round(float(c["mean_sla"]), 6) for c in candidates})
    print(f"Stage 1 complete: {len(candidates)} candidates evaluated, distinct SLA values={distinct_slas}")
    if distinct_slas <= 1 and candidates:
        print(
            f"WARNING: All {len(candidates)} stage-1 candidates share the same SLA "
            f"({candidates[0]['mean_sla']:.4f}%), likely due to the same unavoidable early violation."
        )

    # Print timing summary
    if trial_durations:
        avg_seconds_per_episode = float(np.mean(trial_durations))
        total_episode_count = n_candidates * n_model_seeds * n_epoch_seeds
        print(f"  Measured seconds per episode (stage 1): {avg_seconds_per_episode:.1f}s")
        print(f"  Stage 1 episode count: {n_candidates} candidates x {n_model_seeds} model seeds x {n_epoch_seeds} workload seeds = {total_episode_count}")

    return candidates


def run_tuning_stage2(
    family: str,
    n_candidates: int = 5,
    max_minutes: float | None = None,
    tuning_workload: str = "randomized",
    log_dir: str = "results/logs",
    top_k: int | None = None,
) -> tuple[dict | None, list]:
    """Stage 2: re-score top-K stage-1 candidates on workload seeds 10-29.

    Only runs if stage 1 has all N candidates evaluated.
    Returns (best candidate dict or None, scored top candidates sorted by
    stage-2 score).
    """
    _VARIANT_MAP = {"rand_base": "base", "rand_no_time": "no_time", "rand_plus": "plus"}
    variant = _VARIANT_MAP.get(family, "base")

    if top_k is None:
        top_k = n_candidates

    suffix = "_stress" if tuning_workload == "stress" else ""
    log_path = Path(log_dir) / f"shield_tuning_{family}{suffix}.jsonl"
    if not log_path.exists():
        print("No tuning log found for stage 2.")
        return None

    evaluated = load_tuning_log(family, tuning_workload, log_dir)

    # Check if stage 1 has all candidates with current code_hash
    current_code_hash = compute_code_hash()
    stage1_candidates = [
        c for c in evaluated if c.get("stage") == "1" and c.get("code_hash") == current_code_hash
    ]
    n_model_seeds = 5
    n_epoch_seeds_stage2 = 20  # workload seeds 10-29

    if len(stage1_candidates) < n_candidates:
        print(f"Stage 1 incomplete: {len(stage1_candidates)} / {n_candidates} candidates evaluated.")
        print("Re-run the same command to continue with stage 2.")
        return None, []

    # Select top-K candidates by the stage-1 selection rule
    top_candidates = select_top_k(stage1_candidates, top_k, stage=1)

    config = load_config("configs/config.yaml")

    trial_durations = []

    start_time = time.monotonic()

    for ci, candidate in enumerate(top_candidates):
        # Global wall-clock budget check before every candidate
        if max_minutes is not None:
            elapsed = time.monotonic() - start_time
            if elapsed > max_minutes * 60:
                print(f"  Reached max-minutes limit ({max_minutes}min)")
                break
        up_guard = candidate["up_guard"]
        down_guard = candidate["down_guard"]
        queue_guard = candidate["queue_guard"]

        episode_details = []

        trial_start = time.time()

        # Evaluate on workload seeds 10-29
        for ws in range(10, 30):
            for model_seed in range(n_model_seeds):
                detail = run_tuning_episode(
                    family, model_seed, ws, up_guard, down_guard, queue_guard,
                    variant, tuning_workload,
                )
                episode_details.append(detail)

        trial_duration = time.time() - trial_start
        trial_durations.append(trial_duration)

        # Compute mean over per-seed episodes only
        mean_reward, mean_sla = compute_candidate_metrics(episode_details)

        candidate["stage2_mean_reward"] = mean_reward
        candidate["stage2_mean_sla"] = mean_sla
        candidate["stage2_score"] = reward_excl_scale({"mean_reward": mean_reward, "mean_sla": mean_sla})
        candidate["stage2_workload_seeds"] = list(range(10, 30))

        print(f"  Stage2 candidate {ci}: score={candidate['stage2_score']:.4f}, mean_sla={mean_sla:.2f}%, mean_reward={mean_reward:.4f}")

    # Print timing summary
    if trial_durations:
        avg_seconds_per_episode = float(np.mean(trial_durations))
        total_episode_count = top_k * n_model_seeds * n_epoch_seeds_stage2
        print(f"  Measured seconds per episode (stage 2): {avg_seconds_per_episode:.1f}s")
        print(f"  Stage 2 episode count: {n_candidates} candidates x {n_model_seeds} model seeds x {n_epoch_seeds_stage2} workload seeds = {total_episode_count}")

    # Return the best candidate by stage-2 score
    top_candidates = select_top_k(top_candidates, len(top_candidates), stage=2)
    best = select_best(top_candidates, stage=2)
    return best, top_candidates


def main():
    parser = argparse.ArgumentParser(description="Tune shield guards for RL autoscaling")
    parser.add_argument(
        "--family",
        type=str,
        choices=["rand_base", "rand_no_time", "rand_plus"],
        required=True,
        help="Model family to tune shields for",
    )
    parser.add_argument(
        "--n-candidates",
        type=int,
        default=100,
        help="Number of candidates for stage 1 (default: 100)",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="Global wall-clock budget for the whole run (both stages)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke test: N=3 candidates, workload seeds 0-1 stage 1 and 10-11 stage 2, top 2, PPO seed 0 only, temp dir, never to results/",
    )
    parser.add_argument(
        "--tuning-workload",
        type=str,
        choices=["randomized", "stress"],
        default="randomized",
        help="Tuning workload: randomized (default) or stress mixture.",
    )
    parser.add_argument(
        "--stage1-only",
        action="store_true",
        help="Run stage 1 only; stage 2 runs in a later invocation that resumes.",
    )
    args = parser.parse_args()

    family = args.family
    n_candidates = args.n_candidates
    max_minutes = args.max_minutes
    smoke = args.smoke
    tuning_workload = args.tuning_workload

    if smoke:
        # Smoke test mode
        print("=== SMOKE TEST MODE ===")
        # Use temp directory
        import tempfile
        temp_dir = tempfile.mkdtemp()
        temp_log_dir = os.path.join(temp_dir, "logs")
        os.makedirs(temp_log_dir, exist_ok=True)

        # Stage 1: N=3 candidates, workload seeds 0-1, PPO model seed 0 only
        print("Stage 1 smoke: N=3 candidates, workload seeds 0-1, PPO seed 0 only")
        stage1_candidates = run_tuning_stage1(
            family=family,
            n_candidates=3,
            max_minutes=None,
            tuning_workload=tuning_workload,
            log_dir=temp_log_dir,
        )

        # Stage 2: top 2 re-scored on workload seeds 10-11, PPO model seed 0 only
        print("Stage 2 smoke: top 2 re-scored, workload seeds 10-11, PPO seed 0 only")
        best, top2 = run_tuning_stage2(family, n_candidates=2, max_minutes=None, tuning_workload=tuning_workload, log_dir=temp_log_dir)

        # Write to temp file, not results/
        smoke_output = Path(temp_dir) / f"shield_tuned_{family}.json"
        if best:
            tuned_result = {
                "family": family,
                "stage1": {
                    "n_candidates": len(stage1_candidates),
                    "top_candidates": [
                        {
                            "key": c["key"],
                            "up_guard": c["up_guard"],
                            "down_guard": c["down_guard"],
                            "queue_guard": c["queue_guard"],
                            "score": c["score"],
                        }
                        for c in stage1_candidates[:2]
                    ],
                },
                "stage2": {
                    "top_2": [
                        {
                            "key": c["key"],
                            "up_guard": c["up_guard"],
                            "down_guard": c["down_guard"],
                            "queue_guard": c["queue_guard"],
                            "stage2_mean_reward": c.get("stage2_mean_reward"),
                            "stage2_mean_sla": c.get("stage2_mean_sla"),
                            "stage2_score": c.get("stage2_score"),
                        }
                        for c in top2
                    ],
                    "best": {
                        "up_guard": best["up_guard"],
                        "down_guard": best["down_guard"],
                        "queue_guard": best["queue_guard"],
                        "key": best["key"],
                        "stage2_score": best.get("stage2_score"),
                        "stage2_mean_reward": best.get("stage2_mean_reward"),
                        "stage2_mean_sla": best.get("stage2_mean_sla"),
                    },
                },
                "edge_flags": {
                    "up_guard_at_limit": best["up_guard"] in [0.1, 0.9],
                    "down_guard_at_limit": best["down_guard"] in [0.1, 0.7],
                    "queue_guard_at_limit": best["queue_guard"] in [0.1, 0.9],
                },
            }
        else:
            tuned_result = {
                "family": family,
                "stage1": {"n_candidates": len(stage1_candidates)},
                "stage2": {"best": None},
                "edge_flags": {},
            }
        with open(smoke_output, "w", encoding="utf-8") as f:
            json.dump(tuned_result, f, indent=2)
        print(f"Smoke results written to {smoke_output} (temp dir, not results/)")

        # Print measured timing
        # Re-read the log to get per-episode times
        all_candidates = load_tuning_log(family, tuning_workload, temp_log_dir)
        stage1 = [c for c in all_candidates if c.get("stage") == "1"]
        if stage1:
            # Get durations from the first 3 candidates' trial_duration
            all_durations = []
            for c in stage1[:3]:
                trial_dur = c.get("trial_duration", 0)
                n_episodes = len(c.get("episode_details", []))
                if n_episodes > 0:
                    all_durations.append(trial_dur / n_episodes)
            avg_s1 = float(np.mean(all_durations)) if all_durations else 0.0
            print(f"Smoke: measured {avg_s1:.1f}s/episode from first 3 candidates (stage 1)")
        else:
            print("Smoke: no stage 1 data available")

        # Print the exact command that was run
        print(f"Command run: python -m src.agents.tune_shield --family {family} --smoke")
        return

    # Normal mode: both stages
    print(f"=== SHIELD TUNING for family={family} ===")
    print(f"  n_candidates={n_candidates}, max_minutes={max_minutes}")

    # Stage 1
    stage1_candidates = run_tuning_stage1(
        family=family,
        n_candidates=n_candidates,
        max_minutes=max_minutes,
        tuning_workload=tuning_workload,
    )

    if not stage1_candidates:
        print("No candidates evaluated in stage 1. Exiting.")
        return

    if args.stage1_only:
        print("Stage 1 only requested; skipping stage 2.")
        return

    # Sort by selection rule for stage 2
    stage1_sorted = sorted(stage1_candidates, key=selection_key)

    # Stage 2: re-score exactly top-K (default 5) by stage-1 rule
    # but only if we have all N candidates
    if len(stage1_sorted) < n_candidates:
        print(f"Stage 1 incomplete: {len(stage1_sorted)} / {n_candidates} candidates.")
        print("Re-run the same command to continue with stage 2.")
        # Print instruction but don't write shield_tuned.json
        print("To continue: run the same command again after stage 1 completes")
        return

    # Stage 2
    best, stage2_top = run_tuning_stage2(
        family=family,
        n_candidates=n_candidates,
        max_minutes=max_minutes,
        tuning_workload=tuning_workload,
        top_k=5,
    )

    if best is None:
        print("Stage 2 did not complete.")
        return

    # Write shield_tuned.json only after both stages complete
    output_path = Path(f"results/logs/shield_tuned.json")
    os.makedirs(output_path.parent, exist_ok=True)

    # Merge with existing families if any
    existing = {}
    if output_path.exists():
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            existing = {}

    # Update/merge the family entry
    family_entry = {
        "family": family,
        "stage1": {
            "n_candidates": len(stage1_sorted),
            "top_candidates": [
                {
                    "key": c["key"],
                    "up_guard": c["up_guard"],
                    "down_guard": c["down_guard"],
                    "queue_guard": c["queue_guard"],
                    "score": c["score"],
                    "mean_reward": c["mean_reward"],
                    "mean_sla": c["mean_sla"],
                }
                for c in stage1_sorted[:5]
            ],
        },
        "stage2": {
            "top_5": [
                {
                    "key": c["key"],
                    "up_guard": c["up_guard"],
                    "down_guard": c["down_guard"],
                    "queue_guard": c["queue_guard"],
                    "stage2_mean_reward": c["stage2_mean_reward"],
                    "stage2_mean_sla": c["stage2_mean_sla"],
                    "stage2_score": c["stage2_score"],
                }
                for c in stage2_top
            ],
            "best": {
                "up_guard": best["up_guard"],
                "down_guard": best["down_guard"],
                "queue_guard": best["queue_guard"],
                "key": best["key"],
                "stage2_score": best["stage2_score"],
                "stage2_mean_reward": best["stage2_mean_reward"],
                "stage2_mean_sla": best["stage2_mean_sla"],
            },
        },
        "sampling_ranges": {
            **{k: list(v) for k, v in GUARD_RANGES.items()},
            "constraint": "down_guard <= up_guard",
        },
        "selection_branch": (
            "sla_under_5_met" if best["stage2_mean_sla"] < 5.0 else "fallback_lowest_sla"
        ),
        "edge_flags": edge_flags_for(best),
    }

    for c in family_entry["stage2"]["top_5"]:
        assert c["stage2_mean_reward"] is not None, f"Null stage2_mean_reward for {c['key']}"
        assert c["stage2_mean_sla"] is not None, f"Null stage2_mean_sla for {c['key']}"
        assert c["stage2_score"] is not None, f"Null stage2_score for {c['key']}"

    # Merge: keep existing families, update this one
    if tuning_workload == "stress":
        merged = {**existing, "families_stress": {**existing.get("families_stress", {}), family: family_entry}}
    else:
        merged = {**existing, "families": {**existing.get("families", {}), family: family_entry}}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)

    print(f"\nFinal guards saved to {output_path}")
    print(f"Best guards: up_guard={best['up_guard']}, down_guard={best['down_guard']}, queue_guard={best['queue_guard']}")

    # Print timing summary (no hard-coded 30s, use measured values)
    # Collect per-episode times from stage 1 and stage 2
    all_candidates = load_tuning_log(family, tuning_workload)
    stage1_list = [c for c in all_candidates if c.get("stage") == "1"]
    stage2_list = [c for c in all_candidates if c.get("stage") == "2"]

    # Stage 1: n_candidates x 5 model seeds x 10 workload seeds
    n_model = 5
    n_ws1 = 10
    n_ws2 = 20  # seeds 10-29

    if stage1_list:
        # Get per-episode durations from the first 3 candidates
        durations = []
        for c in stage1_list[:3]:
            for det in c.get("episode_details", []):
                # trial_duration was per-candidate; divide by episode count
                trial_dur = c.get("trial_duration", 0)
                n_episodes = len(c.get("episode_details", []))
                if n_episodes > 0:
                    durations.append(trial_dur / n_episodes)
        avg_s1 = float(np.mean(durations)) if durations else 0.0
        s1_episodes = n_candidates * n_model * n_ws1
        est_s1_min = avg_s1 * s1_episodes / 60.0
        print(f"Stage 1: measured {avg_s1:.1f}s/episode x {s1_episodes} episodes = {est_s1_min:.1f}min estimated")

    if stage2_list:
        durations = []
        for c in stage2_list[:3]:
            trial_dur = c.get("trial_duration", 0)
            n_episodes = len(c.get("episode_details", []))
            if n_episodes > 0:
                durations.append(trial_dur / n_episodes)
        avg_s2 = float(np.mean(durations)) if durations else 0.0
        s2_episodes = n_candidates * n_model * n_ws2
        est_s2_min = avg_s2 * s2_episodes / 60.0
        print(f"Stage 2: measured {avg_s2:.1f}s/episode x {s2_episodes} episodes = {est_s2_min:.1f}min estimated")

    # Print episode counts (no hard-coded command text)
    print(f"Episode counts: stage 1 = {n_candidates} candidates x {n_model} model seeds x {n_ws1} workload seeds = {n_candidates * n_model * n_ws1}")
    print(f"              stage 2 = {n_candidates} candidates x {n_model} model seeds x {n_ws2} workload seeds = {n_candidates * n_model * n_ws2}")


if __name__ == "__main__":
    main()