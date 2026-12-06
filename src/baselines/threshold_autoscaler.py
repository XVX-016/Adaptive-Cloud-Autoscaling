"""Rule-based threshold autoscaler baseline."""

import numpy as np


class ThresholdAutoscaler:
    """CPU utilization threshold autoscaler with cooldown between scaling actions."""

    def __init__(self, up_thr: float, down_thr: float, cooldown: int) -> None:
        """Initialize thresholds and cooldown steps."""
        self.up_thr: float = float(up_thr)
        self.down_thr: float = float(down_thr)
        self.cooldown: int = int(cooldown)
        self._cooldown_remaining: int = 0

    def reset(self) -> None:
        """Reset internal cooldown state at episode start."""
        self._cooldown_remaining = 0

    def act(self, obs: np.ndarray) -> int:
        """Choose scaling action (0=down, 1=no-op, 2=up) from observation."""
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return 1

        cpu_util = float(obs[0])
        if cpu_util > self.up_thr:
            self._cooldown_remaining = self.cooldown
            return 2
        if cpu_util < self.down_thr:
            self._cooldown_remaining = self.cooldown
            return 0
        return 1

    def predict(
        self, obs: np.ndarray, deterministic: bool = True
    ) -> tuple[int, None]:
        """SB3-compatible prediction interface returning (action, state)."""
        _ = deterministic
        return self.act(obs), None
