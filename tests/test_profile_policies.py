"""Tests for the fitted profile, scheduled policy, and predictive policy."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.baselines.predictive import PredictivePolicy
from src.baselines.profile import fit_profile, lead_bin
from src.baselines.scheduled import ScheduledPolicy
from src.env.autoscale_env import load_config

PERCENTILES = (50, 75, 90, 95)


def make_profile(
    values: list[float] | None = None,
    n_bins: int = 20,
    cycle_period: int = 100,
    load_mean: float = 300.0,
) -> dict:
    """Build a hand-made profile dict with the same layout as fit_profile()."""
    vals = values if values is not None else [3.0] * n_bins
    bins = [
        {
            "bin": i,
            "time_of_day": (i + 0.5) / n_bins,
            "required_vms": {f"p{p}": float(vals[i]) for p in PERCENTILES},
            "load_mean": load_mean,
            "samples": 25,
        }
        for i in range(n_bins)
    ]
    return {
        "mode": "train",
        "n_bins": n_bins,
        "cycle_period": cycle_period,
        "target_util": 0.6,
        "vm_capacity": 50.0,
        "percentile": 90,
        "percentiles": list(PERCENTILES),
        "tuning_seeds": [0],
        "bins": bins,
    }


def make_obs(
    cpu_util: float,
    active_vms: int,
    time_of_day: float = 0.49,
    min_vms: int = 1,
    max_vms: int = 20,
) -> np.ndarray:
    """Build a normalized 5D observation matching AutoscaleEnv._get_obs()."""
    vm_norm = (active_vms - min_vms) / max(1, max_vms - min_vms)
    return np.array(
        [cpu_util, 0.0, vm_norm, time_of_day, 0.5], dtype=np.float32
    )


def test_lead_bin_shifts_with_lead_steps() -> None:
    """Lead time moves the chosen bin forward, with wraparound."""
    assert lead_bin(0.49, 0, 100, 20) == 9
    assert lead_bin(0.49, 2, 100, 20) == 10
    assert lead_bin(0.98, 5, 100, 20) == 0


def test_scheduled_profile_desired_and_action() -> None:
    """Scheduled policy uses the lead bin profile value and headroom."""
    values = [3.0] * 20
    values[9] = 2.0
    values[10] = 6.0
    policy = ScheduledPolicy(
        make_profile(values), lead_steps=2, headroom=1.2, startup_delay=2
    )
    policy.reset()

    # Bin 10 (not 9): ceil(6 * 1.2) = 8 -> scale up from 4
    assert policy.desired_vms(make_obs(0.1, 4)) == 8
    assert policy.predict(make_obs(0.1, 4))[0] == 2
    # Already at the scheduled count -> no-op
    assert policy.predict(make_obs(0.1, 8))[0] == 1
    # Above the scheduled count -> scale down
    assert policy.predict(make_obs(0.1, 9))[0] == 0


def test_scheduled_pending_scaleup_blocks_duplicate_request() -> None:
    """A pending scheduled scale-up must not be requested again."""
    values = [3.0] * 20
    values[10] = 4.0  # headroom 1.2 -> desired 5
    policy = ScheduledPolicy(
        make_profile(values), lead_steps=2, headroom=1.2, startup_delay=2
    )
    policy.reset()

    assert policy.predict(make_obs(0.1, 4))[0] == 2
    assert policy.predict(make_obs(0.1, 4))[0] == 1


def test_predictive_forecast_and_reactive_floor() -> None:
    """Predictive desired is max(level-corrected forecast, reactive desired)."""
    values = [3.0] * 20
    values[10] = 12.0
    policy = PredictivePolicy(
        make_profile(values, load_mean=100.0),
        lead_steps=2,
        headroom=1.2,
        ewma_alpha=0.4,
        percentile=90,
        target_util=0.6,
        vm_capacity=50.0,
        startup_delay=2,
    )
    policy.reset()

    # Observed demand 0.5*4*50=100 = bin mean -> forecast 15, reactive 4.
    assert policy.desired_vms(make_obs(0.5, 4)) == 15
    policy.reset()
    assert policy.predict(make_obs(0.5, 4))[0] == 2

    # Small profile bin -> the reactive HPA-style desired wins.
    policy2 = PredictivePolicy(
        make_profile([1.0] * 20, load_mean=1000.0),
        lead_steps=2,
        headroom=1.2,
        ewma_alpha=0.4,
        percentile=90,
        target_util=0.6,
        vm_capacity=50.0,
        startup_delay=2,
    )
    policy2.reset()
    # Reactive: ceil(4*0.9/0.6)=6; forecast is clamped by max_ratio.
    assert policy2.desired_vms(make_obs(0.9, 4)) == 6
    assert policy2.predict(make_obs(0.9, 4))[0] == 2


def test_predictive_notes_censored_demand() -> None:
    """cpu_util = 1.0 marks the demand estimate as censored."""
    policy = PredictivePolicy(
        make_profile(), lead_steps=2, headroom=1.2, startup_delay=2
    )
    policy.reset()
    policy.predict(make_obs(1.0, 4))
    assert policy.censored_steps == 1


def test_fit_profile_blocks_eval_seeds_and_writes_bins(tmp_path: Path) -> None:
    """fit_profile rejects eval seeds and stores percentiles per bin."""
    config = load_config("configs/config.yaml")

    with pytest.raises(AssertionError):
        fit_profile(config, [100], mode="train", output_path=tmp_path / "bad.json")
    with pytest.raises(AssertionError):
        fit_profile(config, [7], mode="train", output_path=tmp_path / "bad.json")

    out = tmp_path / "train.json"
    profile = fit_profile(config, [0, 1], mode="train", output_path=out)
    assert profile["tuning_seeds"] == [0, 1]
    assert profile["n_bins"] == int(config["baselines"]["profile"]["n_bins"])
    assert len(profile["bins"]) == profile["n_bins"]
    for bin_data in profile["bins"]:
        assert bin_data["samples"] > 0
        for p in PERCENTILES:
            assert f"p{p}" in bin_data["required_vms"]
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["bins"][0]["required_vms"].keys() == profile["bins"][0][
        "required_vms"
    ].keys()
