"""Rollout helpers shared by the shield checks and the full evaluation."""

from typing import Any, Callable

import numpy as np

from src.agents.shield import get_observation_variant
from src.agents.randomized_env import RandomizedWorkloadEnv
from src.env.autoscale_env import AutoscaleEnv


def build_env(config: dict, accept_mode: str, seed: int = 100) -> Any:
    """Build a fresh environment for one accepted workload name (matches robust_eval)."""
    mode = f"heldout:{accept_mode}" if accept_mode in ("shift_a", "shift_b") else accept_mode
    if mode.startswith("heldout:"):
        return RandomizedWorkloadEnv(config=config, seed=seed, mode=mode)
    return AutoscaleEnv(config=config, mode=mode)


def run_episode(
    env: Any,
    choose: Callable[[np.ndarray], tuple[int, bool]],
    seed: int,
    reset: Callable[[], None] | None = None,
    static_vms: int | None = None,
) -> dict[str, float]:
    """Roll one episode and return summary metrics.

    ``choose(obs)`` returns ``(action, overrode)`` where ``overrode`` marks a
    step where the shield replaced the wrapped policy's action.
    """
    if reset is not None:
        reset()
    obs, _ = env.reset(seed=seed)
    if static_vms is not None:
        env.unwrapped.active_vms = int(static_vms)

    done = False
    reward_excl = 0.0
    costs: list[float] = []
    vm_counts: list[int] = []
    sla: list[int] = []
    actions = 0
    flips = 0
    overrides = 0
    scale_ups = 0
    steps = 0
    prev_dir: int | None = None

    while not done:
        action, overrode = choose(obs)
        act = int(action)
        obs, _reward, terminated, truncated, info = env.step(act)
        done = bool(terminated or truncated)

        if act != 1:
            actions += 1
            if prev_dir is not None and act != prev_dir:
                flips += 1
            prev_dir = act
        overrides += int(bool(overrode))
        scale_ups += int(act == 2)
        steps += 1
        reward_excl += float(info.get("reward_excl_scale", 0.0))
        costs.append(float(info["cost"]))
        vm_counts.append(int(info["vm_count"]))
        sla.append(int(info["sla_violation"]))

    return {
        "reward_excl_scale": reward_excl,
        "avg_cost": float(np.mean(costs)) if costs else 0.0,
        "avg_vm_count": float(np.mean(vm_counts)) if vm_counts else 0.0,
        "sla_violation_pct": float(100.0 * np.mean(sla)) if sla else 0.0,
        "scaling_actions": float(actions),
        "scale_flips": float(flips),
        "override_frac": float(overrides / steps) if steps else 0.0,
        "scale_up_frac": float(scale_ups / steps) if steps else 0.0,
    }


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    """Average metric dicts and add the count of rows under 5% SLA."""
    keys = rows[0].keys() if rows else []
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["seeds_under_sla"] = float(sum(1 for r in rows if r["sla_violation_pct"] < 5.0))
    out["n"] = float(len(rows))
    return out


def bare_choose(model: Any, variant: str) -> Callable[[np.ndarray], tuple[int, bool]]:
    """Return a chooser that runs the bare PPO policy."""

    def choose(obs: np.ndarray) -> tuple[int, bool]:
        policy_obs = get_observation_variant(obs, variant)
        out = model.predict(policy_obs, deterministic=True)
        action = int(np.asarray(out[0]).reshape(-1)[0]) if np.size(out[0]) else 1
        return action, False

    return choose


def shield_choose(model: Any, shield: Any, variant: str) -> Callable[[np.ndarray], tuple[int, bool]]:
    """Return a chooser that applies the shield and marks overrides."""

    def choose(obs: np.ndarray) -> tuple[int, bool]:
        policy_obs = get_observation_variant(obs, variant)
        out = model.predict(policy_obs, deterministic=True)
        base = int(np.asarray(out[0]).reshape(-1)[0]) if np.size(out[0]) else 1
        action = int(shield.predict(obs, deterministic=True, variant=variant))
        return action, action != base

    return choose


def policy_choose(policy: Any) -> Callable[[np.ndarray], tuple[int, bool]]:
    """Return a chooser for a baseline or static policy."""

    def choose(obs: np.ndarray) -> tuple[int, bool]:
        out = policy.predict(obs, deterministic=True)
        action = int(np.asarray(out[0]).reshape(-1)[0]) if np.size(out[0]) else 1
        return action, False

    return choose
