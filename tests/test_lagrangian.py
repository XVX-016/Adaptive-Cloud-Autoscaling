"""Tests for Lagrangian PPO wrapper and dual-variable updates."""

import hashlib
from pathlib import Path

from src.agents.lagrangian import (
    LagrangianCallback,
    LagrangianRewardWrapper,
    LagrangianState,
)
from src.env.autoscale_env import AutoscaleEnv, load_config


def test_lambda_stays_in_range() -> None:
    """Lambda is clipped to [0.0, 20.0] under extreme SLA fractions."""
    state = LagrangianState(lam=0.0, sla_limit=0.05, lr=1000.0, clip_min=0.0, clip_max=20.0)
    state.update(1.0)
    assert state.lam == 20.0
    state.update(0.0)
    assert state.lam == 0.0


def test_lambda_rises_and_falls() -> None:
    """Lambda increases when SLA > 5% and decreases when SLA < 5%."""
    state = LagrangianState(lam=1.0, sla_limit=0.05, lr=0.05, clip_min=0.0, clip_max=20.0)
    lam_high = state.update(0.20)
    assert lam_high > 1.0
    lam_low = state.update(0.01)
    assert lam_low < lam_high


def test_wrapper_replaces_sla_penalty_and_leaves_env_untouched(tmp_path: Path) -> None:
    """Wrapper swaps fixed SLA penalty for lambda * flag without modifying src/env."""
    env_files = sorted(Path("src/env").glob("*.py"))
    before_hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in env_files}

    config = load_config("configs/config.yaml")
    base_env = AutoscaleEnv(config=config, mode="train")
    state = LagrangianState(lam=2.5, sla_limit=0.05, lr=0.05, clip_min=0.0, clip_max=20.0)
    wrapped = LagrangianRewardWrapper(base_env, state=state)

    obs, _ = wrapped.reset(seed=10)
    assert obs.shape == (5,)
    _, reward, _, _, info = wrapped.step(1)
    expected_base = (
        -(base_env.w_cost * info["cost"])
        - (base_env.w_latency * info["latency"])
        - (state.lam * info["sla_violation"])
        - info["scale_penalty"]
    )
    assert abs(reward - expected_base) < 1e-6

    cb = LagrangianCallback(state=state, update_interval=2, log_path=tmp_path / "lam.csv")
    assert cb.log_path == tmp_path / "lam.csv"

    after_hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in env_files}
    assert before_hashes == after_hashes


def test_lambda_updates_scale_with_lr(tmp_path: Path) -> None:
    """Two dual updates with lr=0.05 and lr=5.0 on known sla_frac=0.25 match expected values."""
    s_small = LagrangianState(lam=0.0, sla_limit=0.05, lr=0.05, clip_min=0.0, clip_max=100.0)
    s_large = LagrangianState(lam=0.0, sla_limit=0.05, lr=5.0, clip_min=0.0, clip_max=100.0)

    cb_small = LagrangianCallback(state=s_small, update_interval=2, log_path=tmp_path / "small.csv")
    cb_large = LagrangianCallback(state=s_large, update_interval=2, log_path=tmp_path / "large.csv")
    assert cb_small.log_path is not None and cb_large.log_path is not None

    # sla_frac = 0.25 -> excess = 0.20; 2 updates: 0.05*0.20 = 0.01 -> 0.02; 5.0*0.20 = 1.0 -> 2.0
    assert abs(s_small.update(0.25) - 0.01) < 1e-9
    assert abs(s_small.update(0.25) - 0.02) < 1e-9
    assert abs(s_large.update(0.25) - 1.0) < 1e-9
    assert abs(s_large.update(0.25) - 2.0) < 1e-9
