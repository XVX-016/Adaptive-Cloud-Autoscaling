"""Tests for model integrity helpers and the MANIFEST check."""

from pathlib import Path

import pytest

from src.env.autoscale_env import load_config
from src.eval.model_guard import (
    MIN_TIMESTEPS,
    assert_full_models,
    load_timesteps,
    model_class,
)
from stable_baselines3 import DQN, PPO

MODELS_DIR = Path("results/models")


def test_model_class_is_inferred_from_name() -> None:
    """The algorithm comes from the file name."""
    assert model_class("results/models/ppo_seed0.zip") is PPO
    assert model_class("results/models/dqn_seed3_stable.zip") is DQN
    with pytest.raises(ValueError):
        model_class("results/models/unknown_seed0.zip")


def test_all_evaluated_models_are_full_training() -> None:
    """Every model the evaluation pipeline uses has enough timesteps."""
    config = load_config("configs/config.yaml")
    seeds = [int(s) for s in config["train"]["train_seeds"]]
    suffix = str(config.get("stable", {}).get("model_suffix", "_stable"))
    models = [
        MODELS_DIR / f"{stem}_seed{s}{extra}.zip"
        for stem in ("dqn", "ppo")
        for s in seeds
        for extra in ("", "_nosafety", suffix)
    ]
    models = [p for p in models if p.exists()]
    if not models:
        pytest.skip("No models trained yet.")
    steps = {p.name: load_timesteps(p) for p in models}
    small = {k: v for k, v in steps.items() if v < MIN_TIMESTEPS}
    assert not small, f"Smoke/incomplete models: {small}"
    assert_full_models(models)


def test_assert_full_models_raises_for_smoke_model() -> None:
    """A model below the threshold stops the run."""
    model = MODELS_DIR / "ppo_seed0.zip"
    if not model.exists():
        pytest.skip("ppc_seed0.zip not found.")
    assert load_timesteps(model) >= MIN_TIMESTEPS
    with pytest.raises(ValueError):
        assert_full_models([model], min_timesteps=10**9)
