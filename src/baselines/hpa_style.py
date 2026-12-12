"""HPA-style autoscaler baseline policy."""

from collections import deque
import math
from typing import Any
import numpy as np

from src.baselines.pending import PendingScaleUps


class HPAStylePolicy:
    """Horizontal Pod Autoscaler-style policy with scale-down stabilization."""

    def __init__(
        self,
        target_util: float = 0.6,
        tolerance: float = 0.1,
        stabilization_steps: int = 5,
        startup_delay: int = 2,
        min_vms: int = 1,
        max_vms: int = 20,
    ) -> None:
        """Initialize HPA-style policy parameters."""
        self.target_util = float(target_util)
        self.tolerance = float(tolerance)
        self.stabilization_steps = max(1, int(stabilization_steps))
        self.startup_delay = max(1, int(startup_delay))
        self.min_vms = int(min_vms)
        self.max_vms = int(max_vms)
        self._desired_history: deque[int] = deque(maxlen=self.stabilization_steps)
        self._pending = PendingScaleUps(self.startup_delay)

    def reset(self) -> None:
        """Reset stabilization window and pending scale-up history."""
        self._desired_history.clear()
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
        """Return (action, None) based on HPA-style desired replica calculation."""
        del deterministic
        cpu = float(obs[0])
        current_vms = self._decode_vms(obs)
        effective_vms = current_vms + self._pending_vms()

        if abs(cpu / max(1e-6, self.target_util) - 1.0) <= self.tolerance:
            raw_desired = current_vms
        else:
            raw_desired = math.ceil(current_vms * cpu / max(1e-6, self.target_util))

        raw_desired = max(self.min_vms, min(self.max_vms, raw_desired))
        self._desired_history.append(raw_desired)

        action = 1
        if raw_desired > effective_vms and effective_vms < self.max_vms:
            action = 2
        elif raw_desired < current_vms:
            desired_down = max(self._desired_history)
            if desired_down < current_vms:
                action = 0

        self._pending.note(action)
        return action, None
