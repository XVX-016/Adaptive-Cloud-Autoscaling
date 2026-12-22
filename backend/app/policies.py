"""Pure-NumPy inference policies and threshold baseline for backend."""

import json
from pathlib import Path
from typing import Any

import numpy as np


class NumpyPolicy:
    """Pure-NumPy MLP policy for exported DQN and PPO models."""

    def __init__(self, npz_path: str | Path) -> None:
        """Load weights from .npz and metadata from its .json sidecar."""
        npz_path = Path(npz_path)
        meta_path = npz_path.with_suffix(".json")
        with meta_path.open("r", encoding="utf-8") as f:
            self.meta: dict[str, Any] = json.load(f)

        data = np.load(npz_path)
        self.num_layers: int = int(self.meta["num_layers"])
        self.activation: str = str(self.meta["activation"])
        self.weights = [data[f"w{i}"] for i in range(self.num_layers)]
        self.biases = [data[f"b{i}"] for i in range(self.num_layers)]

    def _activate(self, x: np.ndarray) -> np.ndarray:
        """Apply hidden layer activation."""
        if self.activation == "tanh":
            return np.tanh(x)
        return np.maximum(0.0, x)

    def predict(
        self, obs: np.ndarray, deterministic: bool = True
    ) -> tuple[int, None]:
        """Return (action, None) matching SB3's predict interface."""
        _ = deterministic
        x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        for i in range(self.num_layers - 1):
            x = x @ self.weights[i].T + self.biases[i]
            x = self._activate(x)
        logits = x @ self.weights[-1].T + self.biases[-1]
        action = int(np.argmax(logits, axis=-1)[0])
        return action, None


class PlusNumpyPolicy(NumpyPolicy):
    """Pure-NumPy MLP policy for 9D 'plus' observation variant."""

    def __init__(self, npz_path: str | Path) -> None:
        """Load weights and initialize previous-action state."""
        super().__init__(npz_path)
        self._prev_action: int = 1

    def reset(self) -> None:
        """Reset previous action to hold (1) at episode start."""
        self._prev_action = 1

    @staticmethod
    def build_plus_obs(
        base_obs: np.ndarray,
        prev_action: int,
        pending_count: int = 0,
        startup_delay: int = 1,
    ) -> np.ndarray:
        """Expand 5D base observation to 9D plus observation."""
        base = np.asarray(base_obs, dtype=np.float32).reshape(-1)
        if base.shape[0] == 9:
            return base
        pending_norm = float(np.clip(pending_count / max(1, startup_delay), 0.0, 1.0))
        one_hot = np.zeros(3, dtype=np.float32)
        one_hot[int(prev_action) % 3] = 1.0
        return np.concatenate(
            [base, np.array([pending_norm], dtype=np.float32), one_hot]
        ).astype(np.float32)

    def predict(
        self,
        obs: np.ndarray,
        deterministic: bool = True,
        env: Any | None = None,
    ) -> tuple[int, None]:
        """Build 9D plus observation if needed, predict action, and update state."""
        pending_count = len(getattr(env, "pending_vms", [])) if env is not None else 0
        startup_delay = int(getattr(env, "startup_delay", 1)) if env is not None else 1
        plus_obs = self.build_plus_obs(
            obs,
            prev_action=self._prev_action,
            pending_count=pending_count,
            startup_delay=startup_delay,
        )
        action, _ = super().predict(plus_obs, deterministic=deterministic)
        self._prev_action = int(action)
        return action, None


class ThresholdPolicy:
    """Rule-based CPU threshold autoscaler reading a baseline JSON."""

    def __init__(self, json_path: str | Path) -> None:
        """Load threshold parameters from JSON."""
        with Path(json_path).open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.scale_up: float = float(cfg["scale_up_threshold"])
        self.scale_down: float = float(cfg["scale_down_threshold"])
        self.cooldown: int = int(cfg["cooldown_steps"])
        self._steps_since_scale: int = self.cooldown

    def reset(self) -> None:
        """Reset cooldown state between episodes."""
        self._steps_since_scale = self.cooldown

    def predict(
        self, obs: np.ndarray, deterministic: bool = True
    ) -> tuple[int, None]:
        """Return (action, None) based on cpu_util (obs[0]) and cooldown."""
        _ = deterministic
        cpu_util = float(obs[0])
        if self._steps_since_scale < self.cooldown:
            self._steps_since_scale += 1
            return 1, None
        if cpu_util > self.scale_up:
            self._steps_since_scale = 0
            return 2, None
        if cpu_util < self.scale_down:
            self._steps_since_scale = 0
            return 0, None
        self._steps_since_scale += 1
        return 1, None
