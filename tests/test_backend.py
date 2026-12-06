"""Tests for FastAPI backend endpoints and parity with original src + SB3."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from stable_baselines3 import DQN, PPO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app.main import app  # noqa: E402
from src.env.autoscale_env import AutoscaleEnv as SrcAutoscaleEnv  # noqa: E402
from src.env.autoscale_env import load_config as src_load_config  # noqa: E402

client = TestClient(app)


def _run_src_episode(algo: str, seed: int = 100, mode: str = "train") -> dict[str, float]:
    """Run original src AutoscaleEnv with SB3 model and compute summary metrics."""
    cfg = src_load_config(str(ROOT / "configs" / "config.yaml"))
    env = SrcAutoscaleEnv(config=cfg, mode=mode)
    meta = json.loads((ROOT / "backend" / "models" / f"{algo}.json").read_text(encoding="utf-8"))
    sb3_path = ROOT / "results" / "models" / f"{meta['seed_model']}.zip"
    model = (
        PPO.load(sb3_path, device="cpu")
        if meta["type"] == "ppo"
        else DQN.load(sb3_path, device="cpu")
    )

    obs, _ = env.reset(seed=seed)
    costs: list[float] = []
    latencies: list[float] = []
    sla_violations: list[int] = []
    reward_excl_scale = 0.0
    scaling_actions = 0
    scale_flips = 0
    last_scale: int | None = None

    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        act_int = int(action)
        obs, _r, terminated, truncated, info = env.step(act_int)
        done = bool(terminated or truncated)
        costs.append(float(info["cost"]))
        latencies.append(float(info["latency"]))
        sla_violations.append(int(info["sla_violation"]))
        reward_excl_scale += float(info["reward_excl_scale"])
        if act_int != 1:
            scaling_actions += 1
            if last_scale is not None and act_int != last_scale:
                scale_flips += 1
            last_scale = act_int

    n = len(costs)
    total_cost = float(np.sum(costs))
    return {
        "total_cost": total_cost,
        "avg_cost": total_cost / n,
        "avg_latency": float(np.mean(latencies)),
        "sla_violation_pct": 100.0 * sum(sla_violations) / n,
        "scaling_actions": float(scaling_actions),
        "scale_flips": float(scale_flips),
        "reward_excl_scale": float(reward_excl_scale),
    }


def test_health() -> None:
    """Verify GET /api/health returns ok."""
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_meta() -> None:
    """Verify GET /api/meta returns expected structure."""
    resp = client.get("/api/meta")
    assert resp.status_code == 200
    data = resp.json()
    assert "dqn" in data["policies"]
    assert data["modes"] == ["train", "unseen"]
    assert "sla_latency_threshold" in data["env"]
    assert "reward_weights" in data["env"]


def test_simulate_parity_and_speed() -> None:
    """Verify /api/simulate matches original src + SB3 within 1e-6 for train/unseen and seeds 100-102."""
    policies = ["dqn", "ppo", "dqn_stable", "ppo_stable"]
    for mode, seed in [("train", 100), ("unseen", 100), ("unseen", 101), ("unseen", 102)]:
        t0 = time.perf_counter()
        resp = client.post(
            "/api/simulate",
            json={"mode": mode, "seed": seed, "policies": policies},
        )
        elapsed = time.perf_counter() - t0
        assert resp.status_code == 200
        assert elapsed < 1.5, f"Simulate ({mode}, seed={seed}) took {elapsed:.3f}s"

        results = resp.json()["results"]
        for algo in policies:
            api_summary = results[algo]["summary"]
            src_summary = _run_src_episode(algo, seed=seed, mode=mode)
            for key, src_val in src_summary.items():
                assert abs(api_summary[key] - src_val) < 1e-6, (
                    f"{mode} seed={seed} {algo}.{key}: API={api_summary[key]} != SRC={src_val}"
                )


def test_replay() -> None:
    """Verify POST /api/replay with percentile and none scaling."""
    trace = [100.0, 150.0, 200.0, 80.0, 120.0]
    for scale_mode in ("none", "percentile"):
        resp = client.post(
            "/api/replay",
            json={"load": trace, "policies": ["dqn", "threshold"], "scale_mode": scale_mode},
        )
        assert resp.status_code == 200
        results = resp.json()["results"]
        assert len(results["dqn"]["load"]) == len(trace)
        assert len(results["threshold"]["action"]) == len(trace)


def test_invalid_inputs() -> None:
    """Verify 422 validation errors for invalid payloads."""
    assert client.post("/api/simulate", json={"mode": "train", "seed": -1, "policies": ["dqn"]}).status_code == 422
    assert client.post("/api/simulate", json={"mode": "invalid", "seed": 100, "policies": ["dqn"]}).status_code == 422
    assert client.post("/api/simulate", json={"mode": "train", "seed": 100, "policies": ["unknown"]}).status_code == 422
    assert client.post("/api/simulate", json={"mode": "train", "seed": 100, "policies": []}).status_code == 422
    assert client.post("/api/replay", json={"load": [1.0] * 5001, "policies": ["dqn"], "scale_mode": "none"}).status_code == 422
    assert client.post("/api/replay", json={"load": [-5.0], "policies": ["dqn"], "scale_mode": "none"}).status_code == 422
