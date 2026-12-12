"""Track scale-up requests that the environment has not applied yet."""

from collections import deque


class PendingScaleUps:
    """Count scale-up actions in flight, matching the environment's delay.

    The env adds a VM one step after it receives action 2. So at a decision
    the requested VM is missing from active_vms for exactly
    startup_delay - 1 earlier decisions. Only those requests are pending.
    """

    def __init__(self, startup_delay: int) -> None:
        """Create a tracker for the given environment startup delay."""
        self.window = max(0, int(startup_delay) - 1)
        self._actions: deque[int] = deque(maxlen=max(1, self.window))

    def reset(self) -> None:
        """Forget all recorded actions."""
        self._actions.clear()

    def note(self, action: int) -> None:
        """Record the action taken at this decision."""
        if self.window > 0:
            self._actions.append(1 if int(action) == 2 else 0)

    def count(self) -> int:
        """Return the number of scale-up requests still in flight."""
        return int(sum(self._actions)) if self.window > 0 else 0
