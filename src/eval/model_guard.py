"""Model integrity helpers: timestep checks shared by eval and export scripts."""

from pathlib import Path

from stable_baselines3 import DQN, PPO

MIN_TIMESTEPS = 90000


def model_class(path: str | Path) -> type:
    """Return the SB3 class that matches the model file name."""
    name = Path(path).name.lower()
    if "ppo" in name:
        return PPO
    if "dqn" in name:
        return DQN
    raise ValueError(f"Cannot infer algorithm from model name: {name}")


def load_timesteps(path: str | Path) -> int:
    """Load a model file and return its number of trained timesteps."""
    return int(model_class(path).load(str(path), device="cpu").num_timesteps)


def print_inventory(paths: list[Path]) -> None:
    """Print every model's file name and num_timesteps."""
    print("Model inventory:")
    for path in paths:
        print(f"  {Path(path).name}: {load_timesteps(path)} timesteps")


def assert_full_models(paths: list[Path], min_timesteps: int = MIN_TIMESTEPS) -> None:
    """Raise ValueError if any model has fewer than min_timesteps steps."""
    bad: list[str] = []
    for path in paths:
        steps = load_timesteps(path)
        if steps < min_timesteps:
            bad.append(f"{Path(path).name} = {steps}")
    if bad:
        raise ValueError(
            f"Smoke/incomplete models are not allowed (need >= {min_timesteps} "
            f"timesteps): " + ", ".join(bad)
        )
