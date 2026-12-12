"""Predictive-style autoscaler baseline policy (profile forecast + level fix)."""

from collections import deque
import math
from typing import Any

import numpy as np

from src.baselines.pending import PendingScaleUps
from src.baselines.profile import lead_bin


class PredictivePolicy:
    """Proactive policy: profile forecast plus a demand level correction.

    Forecast: the fitted profile bin lead_steps ahead, scaled by the ratio of
    an EWMA of observed demand to the profile's mean load in that bin.
    Reactive floor: an HPA-style desired count from cpu_util. The final
    desired count is the larger of the two.

    Note: cpu_util = min(1, demand / capacity), so demand estimates are
    censored (under-estimated) when the queue saturates the active VMs.
    `censored_steps` counts how often this happened.
    """

    def __init__(
        self,
        profile: dict[str, Any],
        lead_steps: int = 3,
        headroom: float = 1.2,
        ewma_alpha: float = 0.4,
        percentile: int = 90,
        target_util: float = 0.6,
        vm_capacity: float = 50.0,
        min_ratio: float = 0.25,
        max_ratio: float = 4.0,
        startup_delay: int = 2,
        min_vms: int = 1,
        max_vms: int = 20,
    ) -> None:
        """Initialize the predictive policy from a fitted profile."""
        self.profile = profile
        self.n_bins = int(profile["n_bins"])
        self.cycle_period = int(profile["cycle_period"])
        self.startup_delay = max(1, int(startup_delay))
        self.lead_steps = max(int(lead_steps), self.startup_delay)
        self.headroom = float(headroom)
        self.ewma_alpha = min(1.0, max(0.0, float(ewma_alpha)))
        self.percentile = int(percentile)
        self.target_util = float(target_util)
        self.vm_capacity = float(vm_capacity)
        self.min_ratio = float(min_ratio)
        self.max_ratio = float(max_ratio)
        self.min_vms = int(min_vms)
        self.max_vms = int(max_vms)
        self._p_key = f"p{self.percentile}"
        if self._p_key not in profile["bins"][0]["required_vms"]:
            raise ValueError(
                f"Profile has no '{self._p_key}'. Fit with percentiles "
                f"that include {self.percentile}."
            )
        self._ewma_demand: float | None = None
        self.censored_steps: int = 0
        self._pending = PendingScaleUps(self.startup_delay)

    def reset(self) -> None:
        """Reset EWMA demand, saturation count, and pending scale-ups."""
        self._ewma_demand = None
        self.censored_steps = 0
        self._pending.reset()

    def _pending_vms(self) -> int:
        """Return the scale-up requests the environment has not applied yet."""
        return self._pending.count()

    def _decode_vms(self, obs: np.ndarray) -> int:
        """Recover current active VM count from normalized observation."""
        return int(round(float(obs[2]) * (self.max_vms - self.min_vms) + self.min_vms))

    def _observe_demand(self, cpu: float, current_vms: int) -> None:
        """Update the EWMA of observed demand in requests per step."""
        if cpu >= 1.0 - 1e-9:
            self.censored_steps += 1
        observed = cpu * current_vms * self.vm_capacity
        if self._ewma_demand is None:
            self._ewma_demand = observed
        else:
            a = self.ewma_alpha
            self._ewma_demand = (1.0 - a) * self._ewma_demand + a * observed

    def desired_vms(self, obs: np.ndarray) -> int:
        """Return max(profile forecast, HPA-style reactive) clamped VM count."""
        cpu = float(obs[0])
        current_vms = self._decode_vms(obs)
        self._observe_demand(cpu, current_vms)

        idx = lead_bin(
            float(obs[3]), self.lead_steps, self.cycle_period, self.n_bins
        )
        bin_data = self.profile["bins"][idx]
        base = float(bin_data["required_vms"][self._p_key])
        load_mean = max(1e-6, float(bin_data["load_mean"]))
        ratio = float(self._ewma_demand or 0.0) / load_mean
        ratio = min(self.max_ratio, max(self.min_ratio, ratio))

        forecast = math.ceil(base * self.headroom * ratio)
        reactive = math.ceil(current_vms * cpu / max(1e-6, self.target_util))
        desired = max(forecast, reactive, self.min_vms)
        return min(self.max_vms, desired)

    def predict(
        self, obs: np.ndarray, deterministic: bool = True
    ) -> tuple[int, Any]:
        """Return (action, None) moving one step toward the desired VM count."""
        del deterministic
        current_vms = self._decode_vms(obs)
        effective_vms = current_vms + self._pending_vms()
        desired = self.desired_vms(obs)

        action = 1
        if desired > effective_vms and effective_vms < self.max_vms:
            action = 2
        elif desired < current_vms:
            action = 0

        self._pending.note(action)
        return action, None
