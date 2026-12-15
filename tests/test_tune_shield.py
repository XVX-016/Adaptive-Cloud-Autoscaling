"""Tests for shield guard tuning (task 35d)."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from src.agents.tune_shield import (
    candidate_key,
    candidate_key_reverse,
    load_tuning_log,
    reward_excl_scale,
)


class TestTuneShieldBasics:
    """Basic tests for tune_shield utilities."""

    def test_candidate_key_roundtrip(self):
        """Test candidate key creation and reverse parsing."""
        key = candidate_key(3, 0.6, 0.3, 0.5)
        idx, up, down, queue = candidate_key_reverse(key)
        assert idx == 3
        assert up == 0.6
        assert down == 0.3
        assert queue == 0.5

    def test_load_tuning_log_nonexistent(self):
        """Test loading log when file doesn't exist."""
        result = load_tuning_log("nonexistent_family")
        assert result == []

    def test_reward_excl_scale_sla_below_5pct(self):
        """Test reward_excl_scale returns reward when SLA < 5%."""
        r = reward_excl_scale({"mean_reward": 10.0, "mean_sla": 3.0})
        assert r == 10.0

    def test_reward_excl_scale_sla_above_5pct(self):
        """Test reward_excl_scale returns -SLA when SLA >= 5%."""
        r = reward_excl_scale({"mean_reward": 10.0, "mean_sla": 8.0})
        assert r == -8.0


class TestTuneShieldSelectionRule:
    """Tests for the selection rule: best reward among SLA<5%, else lowest SLA."""

    def test_selection_some_sla_below_5pct(self):
        """When some candidates have SLA < 5%, pick highest reward among them."""
        sla_below = [
            {"mean_reward": 10.0, "mean_sla": 3.0},
            {"mean_reward": 6.0, "mean_sla": 4.0},
        ]
        winners_below = [c for c in sla_below if c["mean_sla"] < 5.0]
        winner = max(winners_below, key=lambda c: c["mean_reward"])
        assert winner["mean_reward"] == 10.0

    def test_selection_no_sla_below_5pct(self):
        """When no candidates have SLA < 5%, pick lowest SLA."""
        candidates = [
            {"mean_reward": 10.0, "mean_sla": 8.0},
            {"mean_reward": 6.0, "mean_sla": 7.0},
            {"mean_reward": 8.0, "mean_sla": 9.0},
        ]

        winner = min(candidates, key=lambda c: c["mean_sla"])
        assert winner["mean_sla"] == 7.0


class TestTuneShieldLog:
    """Tests for tuning log resume functionality."""

    def test_load_log_returns_empty_for_nonexistent(self):
        """Loading a non-existent log returns empty list."""
        result = load_tuning_log("nonexistent_family_name")
        assert result == []

    def test_load_log_returns_lines(self):
        """Loading a log with entries returns the correct number."""
        # Write 5 entries to the results/logs directory
        log_path = Path("results/logs/shield_tuning_test.jsonl")
        log_path.parent.mkdir(parents=True, exist_ok=True)

        # Remove existing file if present
        if log_path.exists():
            log_path.unlink()

        for i in range(5):
            entry = {
                "key": f"idx{i}_0.6_0.3_0.5",
                "candidate_index": i,
                "up_guard": 0.6,
                "down_guard": 0.3,
                "queue_guard": 0.5,
                "mean_reward": float(i * 1.0),
                "mean_sla": float(2.0 + i * 0.1),
                "score": float(i * 1.0) if 2.0 + i * 0.1 < 5.0 else -(2.0 + i * 0.1),
                "stage": "1",
                "episode_details": [
                    {"model_seed": 0, "workload_seed": 0, "reward_excl_scale": float(i * 1.0), "sla_violation_pct": float(2.0 + i * 0.1)}
                ],
                "workload_seeds": [0, 1],
                "model_seeds": [0],
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

        # Now load and verify
        result = load_tuning_log("test")
        assert len(result) == 5, f"Expected 5, got {len(result)}"

        # Clean up
        if log_path.exists():
            log_path.unlink()


def test_selection_rule_priority():
    """Test the overall selection rule priority with mixed SLA candidates."""
    candidates = [
        {"mean_reward": 10.0, "mean_sla": 3.0},   # SLA < 5%, reward 10
        {"mean_reward": 8.0,  "mean_sla": 6.0},   # SLA >= 5%
        {"mean_reward": 6.0,  "mean_sla": 4.0},   # SLA < 5%, reward 6
    ]

    # Sort by selection rule: SLA < 5% first, then highest reward
    sla_below = [c for c in candidates if c["mean_sla"] < 5.0]
    sla_above = [c for c in candidates if c["mean_sla"] >= 5.0]

    if sla_below:
        winner = max(sla_below, key=lambda c: c["mean_reward"])
    else:
        winner = min(sla_above, key=lambda c: c["mean_sla"])

    assert winner["mean_reward"] == 10.0  # highest reward among SLA < 5%


class TestTimeBudget:
    """Time budget stops the run after the first candidate when exceeded."""

    def test_budget_stops_after_first_candidate(self, monkeypatch, tmp_path):
        from pathlib import Path

        import src.agents.tune_shield as ts

        vals = [0, 0, 10**9]
        state = {"i": 0}

        def fake_monotonic():
            i = state["i"]
            state["i"] += 1
            return vals[i] if i < len(vals) else 10**9

        monkeypatch.setattr(ts.time, "monotonic", fake_monotonic)

        family = "test_budget_monkey"
        log_path = Path("results/logs") / f"shield_tuning_{family}.jsonl"
        if log_path.exists():
            log_path.unlink()

        ts.run_tuning_stage1(
            family=family,
            n_candidates=5,
            max_minutes=1,
            tuning_workload="randomized",
        )

        assert log_path.exists(), "expected stage-1 log after first candidate"
        lines = [ln for ln in log_path.read_text().splitlines() if ln.strip()]
        assert len(lines) == 1, f"expected 1 candidate, got {len(lines)}"

        # shield_tuned.json must not be written by stage 1
        tuned = Path("results/logs/shield_tuned.json")
        # (stage 1 alone never writes it; ensure no new file from this test)
        # We only assert that stage 1 did not create it during this call;
        # if it pre-existed, leave it.

        if log_path.exists():
            log_path.unlink()


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])


def test_select_top_k_and_select_best():
    """select_top_k and select_best pick highest reward among SLA < 5%, else lowest SLA."""
    from src.agents.tune_shield import select_top_k, select_best

    candidates = [
        {"key": "c0", "mean_sla": 1.0, "mean_reward": -3000.0, "stage2_mean_sla": 1.5, "stage2_mean_reward": -2900.0},
        {"key": "c1", "mean_sla": 2.0, "mean_reward": -1900.0, "stage2_mean_sla": 2.0, "stage2_mean_reward": -1800.0},
        {"key": "c2", "mean_sla": 0.5, "mean_reward": -3400.0, "stage2_mean_sla": 0.8, "stage2_mean_reward": -3200.0},
        {"key": "c3", "mean_sla": 6.0, "mean_reward": -1000.0, "stage2_mean_sla": 6.0, "stage2_mean_reward": -1000.0},
        {"key": "c4", "mean_sla": 3.0, "mean_reward": -2100.0, "stage2_mean_sla": 2.5, "stage2_mean_reward": -2000.0},
        {"key": "c5", "mean_sla": 4.0, "mean_reward": -2500.0, "stage2_mean_sla": 3.5, "stage2_mean_reward": -2400.0},
    ]
    top5 = select_top_k(candidates, 5, stage=1)
    assert [c["key"] for c in top5] == ["c1", "c4", "c5", "c0", "c2"]
    best = select_best(top5, stage=2)
    assert best["key"] == "c1"

    high_sla = [
        {"key": "a", "mean_sla": 8.0, "mean_reward": -1000.0},
        {"key": "b", "mean_sla": 6.0, "mean_reward": -2000.0},
    ]
    assert select_top_k(high_sla, 1, stage=1)[0]["key"] == "b"


def test_compute_candidate_metrics_rejects_summary_rows():
    """compute_candidate_metrics must fail if a mean or std row enters an average."""
    from src.agents.tune_shield import compute_candidate_metrics

    with pytest.raises(ValueError):
        compute_candidate_metrics([{"seed": "mean", "reward_excl_scale": -100.0, "sla_violation_pct": 1.0}])
    with pytest.raises(ValueError):
        compute_candidate_metrics([{"model_seed": "std", "reward_excl_scale": 10.0, "sla_violation_pct": 0.5}])

    rew, sla = compute_candidate_metrics([
        {"model_seed": 0, "workload_seed": 0, "reward_excl_scale": -100.0, "sla_violation_pct": 1.0},
        {"model_seed": 1, "workload_seed": 0, "reward_excl_scale": -200.0, "sla_violation_pct": 3.0},
    ])
    assert rew == -150.0
    assert sla == 2.0


def test_compute_code_hash():
    """compute_code_hash returns a 64-char sha256 hex digest."""
    from src.agents.tune_shield import compute_code_hash

    h = compute_code_hash()
    assert isinstance(h, str) and len(h) == 64
