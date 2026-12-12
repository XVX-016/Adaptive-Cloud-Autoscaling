"""Static VM count baseline policy."""

from typing import Any
import numpy as np


class StaticPolicy:
    """Policy that scales to a fixed target VM count and then no-ops."""

    def __init__(
        self,
        n_vms: int = 6,
        min_vms: int = 1,
        max_vms: int = 20,
    ) -> None:
        """Initialize static policy with target VM count."""
        self.min_vms = int(min_vms)
        self.max_vms = int(max_vms)
        self.n_vms = max(self.min_vms, min(self.max_vms, int(n_vms)))

    def reset(self) -> None:
        """Reset internal state (stateless)."""

    def _decode_vms(self, obs: np.ndarray) -> int:
        """Recover current active VM count from normalized observation."""
        return int(round(float(obs[2]) * (self.max_vms - self.min_vms) + self.min_vms))

    def predict(
        self, obs: np.ndarray, deterministic: bool = True
    ) -> tuple[int, Any]:
        """Move toward n_vms by one step, or no-op once reached."""
        del deterministic
        current_vms = self._decode_vms(obs)
        if current_vms < self.n_vms:
            return 2, None
        if current_vms > self.n_vms:
            return 0, None
        return 1, None
