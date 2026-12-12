"""Scheduled-style autoscaler baseline policy driven by a time-of-day profile."""

from collections import deque
import math
from typing import Any

import numpy as np

from src.baselines.pending import PendingScaleUps
from src.baselines.profile import lead_bin


class ScheduledPolicy:
    """Proactive policy that follows the fitted profile ahead of time."""

    def __init__(
        self,
        profile: dict[str, Any],
        lead_steps: int = 3,
        headroom: float = 1.2,
        percentile: int = 90,
        startup_delay: int = 2,
        min_vms: int = 1,
        max_vms: int = 20,
    ) -> None:
        """Initialize the scheduled policy from a fitted profile."""
        self.profile = profile
        self.n_bins = int(profile["n_bins"])
        self.cycle_period = int(profile["cycle_period"])
        self.startup_delay = max(1, int(startup_delay))
        self.lead_steps = max(int(lead_steps), self.startup_delay)
        self.headroom = float(headroom)
        self.percentile = int(percentile)
        self.min_vms = int(min_vms)
        self.max_vms = int(max_vms)
        self._p_key = f"p{self.percentile}"
        if self._p_key not in profile["bins"][0]["required_vms"]:
            raise ValueError(
                f"Profile has no '{self._p_key}'. Fit with percentiles "
                f"that include {self.percentile}."
            )
        self._pending = PendingScaleUps(self.startup_delay)

    def reset(self) -> None:
        """Reset pending scale-up history."""
        self._pending.reset()

    def _pending_vms(self) -> int:
        """Return the scale-up requests the environment has not applied yet."""
        return self._pending.count()

    def _decode_vms(self, obs: np.ndarray) -> int:
        """Recover current active VM count from normalized observation."""
        return int(round(float(obs[2]) * (self.max_vms - self.min_vms) + self.min_vms))

    def desired_vms(self, obs: np.ndarray) -> int:
        """Return the profile VM count for the bin lead_steps ahead."""
        idx = lead_bin(
            float(obs[3]), self.lead_steps, self.cycle_period, self.n_bins
        )
        base = float(self.profile["bins"][idx]["required_vms"][self._p_key])
        desired = math.ceil(base * self.headroom)
        return max(self.min_vms, min(self.max_vms, desired))

    def predict(
        self, obs: np.ndarray, deterministic: bool = True
    ) -> tuple[int, Any]:
        """Return (action, None) moving one step toward the scheduled VM count."""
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
