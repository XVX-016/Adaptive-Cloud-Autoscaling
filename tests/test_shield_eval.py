"""Tests for shield evaluation averaging (task 35e)."""

import pandas as pd

from src.eval.shield_eval import mean_excluding_summary


def test_mean_excluding_summary_ignores_summary_rows():
    """A mean/std row must never enter an average."""
    df = pd.DataFrame(
        [
            {"seed": 0, "sla_violation_pct": 1.0},
            {"seed": 1, "sla_violation_pct": 3.0},
            {"seed": "mean", "sla_violation_pct": 999.0},  # would bias naive mean
            {"seed": "std", "sla_violation_pct": 999.0},
        ]
    )
    assert mean_excluding_summary(df, "sla_violation_pct") == 2.0


def test_mean_excluding_summary_empty():
    assert mean_excluding_summary(pd.DataFrame(), "sla_violation_pct") is None
    assert mean_excluding_summary(None, "sla_violation_pct") is None
    assert mean_excluding_summary(pd.DataFrame([{"seed": 0}]), "missing") is None


def test_build_env_all_four_modes():
    """build_env supports train, unseen, shift_a, shift_b and runs 5 no-op steps."""
    from src.env.autoscale_env import load_config
    from src.eval.shield_rollout import build_env

    cfg = load_config("configs/config.yaml")
    for mode in ["train", "unseen", "shift_a", "shift_b"]:
        env = build_env(cfg, mode, seed=100)
        obs, _ = env.reset(seed=100)
        assert obs is not None
        for _ in range(5):
            obs, _r, term, trunc, _info = env.step(1)
            if term or trunc:
                break
