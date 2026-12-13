"""Tests for randomised workload training and observation variants (task 28)."""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

from src.agents.obs_variants import make_obs_variant, observation_dim
from src.agents.randomized_env import (
    RandomizedWorkloadEnv,
    check_training_seed,
    resolve_workload_params,
)
from src.env.autoscale_env import AutoscaleEnv, load_config


def make_config() -> dict:
    """Load the project config."""
    return load_config("configs/config.yaml")


def test_randomization_changes_params_across_episodes() -> None:
    """Two episodes of one seed draw different workload parameters."""
    env = RandomizedWorkloadEnv(make_config(), seed=0)
    env.reset(seed=0)
    first = dict(env.params)
    env.reset(seed=0)
    second = dict(env.params)
    assert first != second


def test_randomization_is_reproducible_for_seed_and_episode() -> None:
    """A fixed (seed, episode) gives identical parameters and loads."""
    cfg = make_config()
    env = RandomizedWorkloadEnv(cfg, seed=1)

    env.reset_episode(seed=1, episode_index=4)
    params_a = dict(env.params)
    loads_a = [env.step(1)[4]["load"] for _ in range(20)]

    env.reset_episode(seed=1, episode_index=4)
    params_b = dict(env.params)
    loads_b = [env.step(1)[4]["load"] for _ in range(20)]

    assert params_a == params_b
    assert loads_a == loads_b


def test_sampled_params_stay_inside_ranges() -> None:
    """Every sampled parameter lies inside its configured range."""
    cfg = make_config()
    env = RandomizedWorkloadEnv(cfg, seed=2)
    for episode in range(30):
        env.reset_episode(seed=2, episode_index=episode)
        for name, value in env.params.items():
            low, high = cfg["randomized_train"][name]
            assert low <= value <= high, f"{name}={value} outside [{low}, {high}]"


@pytest.mark.parametrize("seed", [100, 101, 102, 103, 104])
def test_evaluation_seeds_are_rejected(seed: int) -> None:
    """Randomised training refuses the reserved evaluation seeds."""
    with pytest.raises(AssertionError):
        RandomizedWorkloadEnv(make_config(), seed=seed)
    with pytest.raises(AssertionError):
        check_training_seed(seed, make_config())


def test_heldout_mode_uses_fixed_params_and_allows_eval_seed() -> None:
    """Heldout mode loads the named fixed config, also on evaluation seeds."""
    cfg = make_config()
    env = RandomizedWorkloadEnv(cfg, seed=100, mode="heldout:shift_a")
    env.reset(seed=100)
    expected = resolve_workload_params(cfg, "heldout:shift_a")
    assert env.params == expected
    env.reset(seed=100)
    assert env.params == expected
    assert env.params["cycle_period"] == cfg["heldout"]["shift_a"]["cycle_period"]


def test_heldout_rejects_unknown_name() -> None:
    """An unknown heldout name raises a clear error."""
    with pytest.raises(ValueError):
        RandomizedWorkloadEnv(make_config(), seed=0, mode="heldout:nope")


def test_eval_seed_passed_to_reset_is_rejected() -> None:
    """A reset call with an evaluation seed stops randomised training."""
    env = RandomizedWorkloadEnv(make_config(), seed=0)
    with pytest.raises(AssertionError):
        env.reset(seed=102)


@pytest.mark.parametrize("variant", ["base", "no_time", "plus"])
def test_obs_variant_shapes_and_values(variant: str) -> None:
    """Wrappers give the expected shape, range, and values."""
    cfg = make_config()
    base = AutoscaleEnv(config=cfg, mode="train")
    env = make_obs_variant(base, variant)
    dim = observation_dim(variant)
    assert isinstance(env.observation_space, spaces.Box)
    assert env.observation_space.shape == (dim,)

    obs, _ = env.reset(seed=0)
    assert obs.shape == (dim,)
    assert obs.dtype == np.float32
    assert float(obs.min()) >= 0.0 and float(obs.max()) <= 1.0

    obs, reward, term, trunc, info = env.step(2)
    assert obs.shape == (dim,)
    assert isinstance(reward, float)
    assert "vm_count" in info


def test_no_time_drops_time_of_day() -> None:
    """no_time equals base without index 3."""
    cfg = make_config()
    base = AutoscaleEnv(config=cfg, mode="train")
    obs, _ = base.reset(seed=3)
    wrapped = make_obs_variant(base, "no_time")
    out, _ = wrapped.reset(seed=3)
    assert np.allclose(out, obs[np.array([0, 1, 2, 4])])
    assert out.shape == (4,)


def test_plus_values() -> None:
    """plus appends normalised pending count and previous action one-hot."""
    cfg = make_config()
    base = AutoscaleEnv(config=cfg, mode="train")
    env = make_obs_variant(base, "plus")
    obs, _ = env.reset(seed=5)
    assert obs.shape == (9,)
    # After reset: previous action is no-op, so one-hot is [0, 1, 0].
    assert np.isclose(obs[5], 0.0)
    assert np.allclose(obs[6:9], np.array([0.0, 1.0, 0.0]))
    # A scale-up is pending for startup_delay - 1 steps -> 1 / 2 pending.
    obs_up, _, _, _, _ = env.step(2)
    assert np.isclose(obs_up[5], 1.0 / base.startup_delay)
    assert np.allclose(obs_up[6:9], np.array([0.0, 0.0, 1.0]))


def test_sb3_accepts_base_wrapped_env() -> None:
    """The wrapped base variant still passes SB3's check_env-style spaces."""
    cfg = make_config()
    env = make_obs_variant(AutoscaleEnv(config=cfg, mode="train"), "base")
    assert env.action_space == gym.spaces.Discrete(3)
    obs, _ = env.reset(seed=7)
    assert env.observation_space.contains(obs)
