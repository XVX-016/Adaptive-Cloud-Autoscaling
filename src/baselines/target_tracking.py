"""Target-tracking-style autoscaler baseline policy."""

from collections import deque
import math
from typing import Any
import numpy as np

from src.baselines.pending import PendingScaleUps


class TargetTrackingPolicy:
    """Asymmetric target-tracking policy with scale-out cooldown and scale-in consecutive check."""

    def __init__(
        self,
        target_util: float = 0.6,
        scale_out_cooldown: int = 1,
        scale_in_consecutive: int = 5,
        startup_delay: int = 2,
        min_vms: int = 1,
        max_vms: int = 20,
    ) -> None:
        """Initialize target-tracking-style policy parameters."""
        self.target_util = float(target_util)
        self.scale_out_cooldown = max(0, int(scale_out_cooldown))
        self.scale_in_consecutive = max(1, int(scale_in_consecutive))
        self.startup_delay = max(1, int(startup_delay))
        self.min_vms = int(min_vms)
        self.max_vms = int(max_vms)
        self._cooldown_rem: int = 0
        self._low_streak: int = 0
        self._pending = PendingScaleUps(self.startup_delay)

    def reset(self) -> None:
        """Reset cooldown, consecutive scale-in counter, and pending scale-ups."""
        self._cooldown_rem = 0
        self._low_streak = 0
        self._pending.reset()

    def _decode_vms(self, obs: np.ndarray) -> int:
        """Recover current active VM count from normalized observation."""
        return int(round(float(obs[2]) * (self.max_vms - self.min_vms) + self.min_vms))

    def _pending_vms(self) -> int:
        """Return the scale-up requests the environment has not applied yet."""
        return self._pending.count()

    def predict(
        self, obs: np.ndarray, deterministic: bool = True
    ) -> tuple[int, Any]:
        """Return (action, None) using asymmetric target tracking."""
        del deterministic
        cpu = float(obs[0])
        current_vms = self._decode_vms(obs)
        effective_vms = current_vms + self._pending_vms()
        desired = math.ceil(current_vms * cpu / max(1e-6, self.target_util))
        desired = max(self.min_vms, min(self.max_vms, desired))

        action = 1
        if desired > effective_vms and effective_vms < self.max_vms:
            self._low_streak = 0
            if self._cooldown_rem == 0:
                self._cooldown_rem = self.scale_out_cooldown
                action = 2
            else:
                self._cooldown_rem -= 1
        else:
            if self._cooldown_rem > 0:
                self._cooldown_rem -= 1
            if desired < current_vms:
                self._low_streak += 1
                if self._low_streak >= self.scale_in_consecutive:
                    self._low_streak = 0
                    action = 0
            else:
                self._low_streak = 0

        self._pending.note(action)
        return action, None
