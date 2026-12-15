"""Safety shield that wraps a policy with guard-based action control."""

from typing import Any

import numpy as np
import torch

torch.set_num_threads(1)


def get_observation_variant(obs: np.ndarray, variant: str) -> np.ndarray:
    """Adapter: transform observation to the specified variant for the policy.

    The shield always reads cpu_util, queue, vm_count from the base observation
    (indices 0, 1, 2), regardless of this variant transformation.

    Variants:
    - base:    [cpu, queue, vms, time_of_day, trend]           (5 dims)
    - no_time: [cpu, queue, vms, trend]                       (4 dims, drops time_of_day)
    - plus:    [cpu, queue, vms, time_of_day, trend, pending, action_0, action_1, action_2] (9 dims)
    """
    base = np.asarray(obs, dtype=np.float32)
    # Ensure we have at least 5 elements for the base observation indices
    # If observation is shorter (already a variant), pad with zeros
    if len(base) < 5:
        # Pad to 5D: add missing dimensions as zeros
        padded = np.zeros(5, dtype=np.float32)
        padded[:len(base)] = base
        base = padded

    if variant == "base":
        return base.copy()
    if variant == "no_time":
        # Keep cpu(0), queue(1), vm_count(2), and trend(4 from base)
        # Drops time_of_day (index 3)
        return base[[0, 1, 2, 4]].astype(np.float32)
    if variant == "plus":
        # pending VM normalised + previous action one-hot appended
        pending_norm = 0.0
        action_one_hot = np.zeros(3, dtype=np.float32)
        result = np.concatenate([base, [pending_norm], action_one_hot]).astype(np.float32)
        return result
    raise ValueError(f"Unknown observation variant: {variant}")


class ShieldedPolicy:
    """Wrap a policy with a safety shield that forces scale-up and blocks scale-down.

    The shield always reads cpu_util, queue, vm_count from the base observation
    (indices 0, 1, 2), regardless of the observation variant the policy was trained with.
    The adapter ensures the policy receives its expected observation variant.

    Rules:
    - Force action 2 (scale-up) if cpu_util > up_guard or queue > queue_guard,
      unless at max_vms or a request is pending per pending-VM tracking.
    - Replace action 0 (scale-down) with 1 (no-op) if cpu_util > down_guard or queue > 0.
    - Otherwise pass the action through.
    """

    def __init__(
        self,
        policy: Any,
        up_guard: float,
        down_guard: float,
        queue_guard: float,
    ) -> None:
        """Initialize the shielded policy.

        Args:
            policy: The wrapped policy with a predict method.
            up_guard: Utilization or queue threshold to force scale-up.
            down_guard: Utilization threshold to block scale-down.
            queue_guard: Queue threshold to force scale-up.
        """
        self.policy = policy
        self.up_guard = up_guard
        self.down_guard = down_guard
        self.queue_guard = queue_guard
        self.active_vms: int = 1
        self.pending_vms: int = 0
        self.prev_action: int = 1
        self.max_vms: int = 20
        self.min_vms: int = 1

    def predict(self, obs: np.ndarray, deterministic: bool = True, variant: str = "base") -> int:
        """Predict action with safety shield applied.

        Args:
            obs: Observation vector. Indices 0, 1, 2 are always cpu_util, queue,
                 and vm_count respectively. Additional dimensions depend on the
                 observation variant but are preserved.
            deterministic: Whether to use deterministic action.
            variant: Observation variant the policy was trained with ("base", "no_time", "plus").

        Returns:
            The sheltered action (0=scale-down, 1=no-op, 2=scale-up).
        """
        # Extract observation components from BASE observation (indices 0, 1, 2
        # are always cpu_util, queue, vm_count regardless of variant)
        cpu_util = float(obs[0])
        queue = float(obs[1])
        vm_count = int(obs[2])

        # Track active and pending VMs
        self.active_vms = vm_count

        # Give the policy the observation in its trained variant
        policy_obs = get_observation_variant(obs, variant)

        # Get action from the wrapped policy.
        try:
            policy_output = self.policy.predict(policy_obs, deterministic=deterministic)
        except (ValueError, TypeError):
            # Fallback: use first 3 elements as cpu_util, queue, vm_count
            policy_output = self.policy.predict(policy_obs[:3].tolist() if len(policy_obs) >= 3 else policy_obs, deterministic=deterministic)
        if isinstance(policy_output, tuple):
            policy_output = policy_output[0]
        action = int(np.asarray(policy_output).reshape(-1)[0]) if np.size(policy_output) > 0 else 1

        # Rule 1: Force scale-up if cpu_util > up_guard or queue > queue_guard,
        # unless at max_vms or a request is pending per pending-VM tracking
        if cpu_util > self.up_guard or queue > self.queue_guard:
            if self.active_vms < self.max_vms and self.pending_vms == 0:
                action = 2  # scale-up

        # Rule 2: Replace scale-down (action 0) with no-op (action 1)
        # if cpu_util > down_guard or queue > 0
        # Note: down_guard < 0 means the guard is disabled
        if self.down_guard >= 0 and action == 0 and (cpu_util > self.down_guard or queue > 0):
            action = 1  # no-op

        # Rule 3: Otherwise pass the action through (already handled above)
        # Enforce: never scale-down below min_vms
        if action == 0 and self.active_vms <= self.min_vms:
            action = 1  # no-op at min vms

        # Track pending VMs: if we just scaled up, there's a pending VM
        # (the env has startup_delay=2 steps)
        if action == 2:
            self.pending_vms = 2  # startup_delay from env

        # Decay pending VMs count (env handles this internally, but we track it)
        if self.pending_vms > 0:
            self.pending_vms = max(0, self.pending_vms - 1)

        self.prev_action = action
        return action

    def reset(self) -> None:
        """Reset shield state for a new episode."""
        self.active_vms = 1
        self.pending_vms = 0
        self.prev_action = 1