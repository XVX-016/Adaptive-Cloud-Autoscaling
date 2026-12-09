"""Parity test comparing /api/replay output with src AutoscaleEnv."""

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.main import app, state  # noqa: E402
from src.env.autoscale_env import AutoscaleEnv as SrcAutoscaleEnv  # noqa: E402


@pytest.mark.parametrize("scale_mode", ["mean", "peak", "percentile", "none"])
def test_replay_parity_with_src_env(scale_mode: str) -> None:
    """Verify /api/replay matches src AutoscaleEnv within 1e-6 for each scale_mode."""
    client = TestClient(app)
    synthetic_trace = [
        float(50.0 + 30.0 * np.sin(2.0 * np.pi * t / 25.0)) for t in range(40)
    ]

    resp = client.post(
        "/api/replay",
        json={
            "load": synthetic_trace,
            "policies": ["threshold"],
            "scale_mode": scale_mode,
        },
    )
    assert resp.status_code == 200
    rollout = resp.json()["results"]["threshold"]

    # Step src AutoscaleEnv with the exact scaled load and same warm-start VM count
    src_env = SrcAutoscaleEnv(config=state.config, mode="train")
    src_env.reset(seed=None)
    scaled_loads = rollout["load"]

    class _TraceStub:
        cycle_period = int(state.config["workload"]["cycle_period"])
        base_rate = float(state.config["workload"]["base_rate"])

        def reset(self, seed: int | None = None) -> None:
            pass

        def next_load(self, step: int) -> float:
            return float(scaled_loads[min(step, len(scaled_loads) - 1)])

    src_env.workload = _TraceStub()
    # Apply the same warm-start rule as backend
    first_load = scaled_loads[0]
    target_vms = int(np.ceil(first_load / max(1e-6, 0.7 * src_env.vm_capacity)))
    src_env.active_vms = int(np.clip(target_vms, src_env.min_vms, src_env.max_vms))

    for step_idx, action in enumerate(rollout["action"]):
        _, _, _, _, info = src_env.step(int(action))
        assert abs(info["load"] - rollout["load"][step_idx]) < 1e-6
        assert info["vm_count"] == rollout["vm_count"][step_idx]
        assert abs(info["latency"] - rollout["latency"][step_idx]) < 1e-6
        assert abs(info["cost"] - rollout["cost"][step_idx]) < 1e-6
        assert info["sla_violation"] == rollout["sla_violation"][step_idx]
