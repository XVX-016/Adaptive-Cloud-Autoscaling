"""FastAPI backend for Safe Multi-Objective RL Cloud Autoscaling."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .env.autoscale_env import AutoscaleEnv, load_config
from .policies import NumpyPolicy, ThresholdPolicy
from .schemas import (
    VALID_POLICIES,
    PolicyRollout,
    ReplayRequest,
    SimulateRequest,
    SimulationResponse,
    SummaryMetrics,
)

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"
MODELS_DIR = BASE_DIR / "models"
CONFIG_DIR = BASE_DIR / "config"


class AppState:
    """Container for config and preloaded policies."""

    config: dict[str, Any] = {}
    policies: dict[str, NumpyPolicy | ThresholdPolicy] = {}
    loaded: bool = False


state = AppState()


def load_resources() -> None:
    """Load configuration and all policies once."""
    if state.loaded:
        return
    state.config = load_config(str(CONFIG_PATH))
    state.policies = {
        "dqn": NumpyPolicy(MODELS_DIR / "dqn.npz"),
        "ppo": NumpyPolicy(MODELS_DIR / "ppo.npz"),
        "dqn_stable": NumpyPolicy(MODELS_DIR / "dqn_stable.npz"),
        "ppo_stable": NumpyPolicy(MODELS_DIR / "ppo_stable.npz"),
        "threshold": ThresholdPolicy(CONFIG_DIR / "best_baseline.json"),
        "threshold_stable": ThresholdPolicy(CONFIG_DIR / "best_baseline_stable.json"),
    }
    state.loaded = True


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load models on startup."""
    load_resources()
    yield


app = FastAPI(title="RL-Autoscaler API", version="1.0.0", lifespan=lifespan)

raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000")
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _run_episode(
    env: AutoscaleEnv,
    policy: NumpyPolicy | ThresholdPolicy,
    seed: int | None = None,
) -> PolicyRollout:
    """Run a single deterministic episode and collect per-step + summary metrics."""
    if isinstance(policy, ThresholdPolicy):
        policy.reset()

    obs, _ = env.reset(seed=seed)
    loads: list[float] = []
    vm_counts: list[int] = []
    latencies: list[float] = []
    costs: list[float] = []
    sla_violations: list[int] = []
    actions: list[int] = []

    total_reward_excl_scale = 0.0
    scaling_actions = 0
    scale_flips = 0
    last_scale_action: int | None = None

    done = False
    while not done:
        action, _ = policy.predict(obs, deterministic=True)
        obs, _reward, terminated, truncated, info = env.step(int(action))
        done = bool(terminated or truncated)

        loads.append(float(info["load"]))
        vm_counts.append(int(info["vm_count"]))
        latencies.append(float(info["latency"]))
        costs.append(float(info["cost"]))
        sla_violations.append(int(info["sla_violation"]))
        actions.append(int(action))
        total_reward_excl_scale += float(info["reward_excl_scale"])

        if action != 1:
            scaling_actions += 1
            if last_scale_action is not None and action != last_scale_action:
                scale_flips += 1
            last_scale_action = int(action)

    n = max(1, len(costs))
    total_cost = float(np.sum(costs))
    summary = SummaryMetrics(
        total_cost=total_cost,
        avg_cost=total_cost / n,
        avg_latency=float(np.mean(latencies)) if latencies else 0.0,
        sla_violation_pct=100.0 * sum(sla_violations) / n,
        scaling_actions=scaling_actions,
        scale_flips=scale_flips,
        reward_excl_scale=float(total_reward_excl_scale),
    )
    return PolicyRollout(
        load=loads,
        vm_count=vm_counts,
        latency=latencies,
        cost=costs,
        sla_violation=sla_violations,
        action=actions,
        summary=summary,
    )


@app.get("/api/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    """Return available policies, modes, and environment configuration."""
    load_resources()
    cfg = state.config
    env_cfg = cfg["env"]
    rew_cfg = cfg["reward"]
    return {
        "policies": list(VALID_POLICIES),
        "modes": ["train", "unseen"],
        "env": {
            "state_features": [
                "cpu_util",
                "queue_norm",
                "vm_norm",
                "time_norm",
                "trend_norm",
            ],
            "actions": {"0": "scale_down", "1": "hold", "2": "scale_up"},
            "min_vms": int(env_cfg["min_vms"]),
            "max_vms": int(env_cfg["max_vms"]),
            "initial_vms": int(env_cfg["initial_vms"]),
            "episode_len": int(env_cfg["episode_len"]),
            "sla_latency_threshold": float(env_cfg["sla_latency_threshold"]),
            "reward_weights": {
                "w_cost": float(rew_cfg["w_cost"]),
                "w_latency": float(rew_cfg["w_latency"]),
                "w_sla": float(rew_cfg["w_sla"]),
                "sla_penalty": float(rew_cfg["sla_penalty"]),
                "w_scale": float(rew_cfg.get("w_scale", 0.0)),
            },
        },
    }


@app.post("/api/simulate", response_model=SimulationResponse)
def simulate(req: SimulateRequest) -> SimulationResponse:
    """Run deterministic simulation across requested policies."""
    load_resources()
    results: dict[str, PolicyRollout] = {}
    for name in req.policies:
        env = AutoscaleEnv(config=state.config, mode=req.mode)
        results[name] = _run_episode(env, state.policies[name], seed=req.seed)
    return SimulationResponse(results=results)


@app.post("/api/replay", response_model=SimulationResponse)
def replay(req: ReplayRequest) -> SimulationResponse:
    """Replay a user-supplied load trace across requested policies."""
    load_resources()
    results: dict[str, PolicyRollout] = {}
    for name in req.policies:
        env = AutoscaleEnv(
            config=state.config,
            load_trace=req.load,
            scale_mode=req.scale_mode,
        )
        results[name] = _run_episode(env, state.policies[name], seed=None)
    return SimulationResponse(results=results)
