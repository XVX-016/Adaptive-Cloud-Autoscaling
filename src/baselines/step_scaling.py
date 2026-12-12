"""Step-scaling-style autoscaler baseline policy."""

from collections import deque
from typing import Any, Sequence
import numpy as np

from src.baselines.pending import PendingScaleUps


class StepScalingPolicy:
    """Step-scaling-style policy mapping CPU thresholds to queued +/-1 actions."""

    def __init__(
        self,
        thresholds: Sequence[float] = (0.55, 0.75, 0.9, 0.3),
        adjustments: Sequence[int] = (1, 2, 4, -1),
        cooldown: int = 2,
        startup_delay: int = 2,
        min_vms: int = 1,
        max_vms: int = 20,
    ) -> None:
        """Initialize step-scaling-style policy parameters.

        thresholds: [up1, up2, up3, down1]
        adjustments: [adj_up1, adj_up2, adj_up3, adj_down1]
        """
        self.thresholds = [float(t) for t in thresholds]
        self.adjustments = [int(a) for a in adjustments]
        self.cooldown = max(0, int(cooldown))
        self.startup_delay = max(1, int(startup_delay))
        self.min_vms = int(min_vms)
        self.max_vms = int(max_vms)
        self._action_queue: deque[int] = deque()
        self._cooldown_rem: int = 0
        self._pending = PendingScaleUps(self.startup_delay)

    def reset(self) -> None:
        """Reset queued actions, cooldown counter, and pending scale-ups."""
        self._action_queue.clear()
        self._cooldown_rem = 0
        self._pending.reset()

    def _decode_vms(self, obs: np.ndarray) -> int:
        """Recover current active VM count from normalized observation."""
        return int(round(float(obs[2]) * (self.max_vms - self.min_vms) + self.min_vms))

    def _pending_vms(self) -> int:
        """Return the scale-up requests the environment has not applied yet."""
        return self._pending.count()

    def _compute_adjustment(self, cpu: float) -> int:
        """Map CPU utilization to an integer VM adjustment."""
        up_pairs = sorted(
            zip(self.thresholds[:-1], self.adjustments[:-1]),
            key=lambda x: x[0],
            reverse=True,
        )
        for thresh, adj in up_pairs:
            if cpu >= thresh:
                return adj
        if cpu <= self.thresholds[-1]:
            return self.adjustments[-1]
        return 0

    def predict(
        self, obs: np.ndarray, deterministic: bool = True
    ) -> tuple[int, Any]:
        """Return (action, None) from queued steps or new threshold evaluation."""
        del deterministic
        if self._action_queue:
            action = self._action_queue.popleft()
            self._pending.note(action)
            return action, None

        if self._cooldown_rem > 0:
            self._cooldown_rem -= 1
            self._pending.note(1)
            return 1, None

        cpu = float(obs[0])
        current_vms = self._decode_vms(obs)
        pending = self._pending_vms()
        adj = self._compute_adjustment(cpu)
        if adj > 0:
            # Pending scale-ups already cover part of the requested step.
            adj = min(adj - pending, self.max_vms - current_vms - pending)
        if adj > 0:
            for _ in range(adj):
                self._action_queue.append(2)
            self._cooldown_rem = self.cooldown
            action = self._action_queue.popleft()
            self._pending.note(action)
            return action, None
        if adj < 0:
            for _ in range(-adj):
                self._action_queue.append(0)
            self._cooldown_rem = self.cooldown
            self._pending.note(1)
            return self._action_queue.popleft(), None

        self._pending.note(1)
        return 1, None
