"""Smoke tests for robust training: 5000 steps per algo and variant."""

import hashlib
import json
import time
from pathlib import Path

import pytest

from src.agents.obs_variants import VARIANTS
from src.agents.train_robust import ALGOS, train_robust


def sha256_models(models_dir: Path) -> dict[str, str]:
    """Return a name -> SHA-256 map for every model file in a folder."""
    hashes: dict[str, str] = {}
    if not models_dir.exists():
        return hashes
    for path in sorted(models_dir.glob("*")):
        if path.is_file():
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_robust_smoke(algo: str, variant: str, tmp_path: Path) -> None:
    """Train 5000 steps into tmp_path and leave results/models untouched."""
    models_dir = Path("results/models")
    before = sha256_models(models_dir)

    start = time.perf_counter()
    model_path = train_robust(
        algo=algo,
        variant=variant,
        seed=0,
        timesteps=5000,
        out_dir=tmp_path,
    )
    elapsed = time.perf_counter() - start

    after = sha256_models(models_dir)
    assert after == before, "Robust smoke training changed results/models"

    assert model_path == tmp_path / "models" / f"{algo}_seed0_rand_{variant}.zip"
    assert model_path.exists(), f"Missing model at {model_path}"
    log_path = tmp_path / "logs" / f"{algo}_seed0_rand_{variant}.csv"
    assert log_path.exists(), f"Missing log at {log_path}"

    sidecar = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["variant"] == variant
    assert sidecar["algo"] == algo
    assert sidecar["num_timesteps"] >= 5000
    assert len(sidecar["config_hash"]) == 64
    print(f"{algo}/{variant}: {5000 / elapsed:.0f} steps/s")


def test_eval_seed_is_rejected(tmp_path: Path) -> None:
    """Robust training must refuse a reserved evaluation seed."""
    with pytest.raises(ValueError):
        train_robust(
            algo="dqn", variant="base", seed=100, timesteps=1000, out_dir=tmp_path
        )


def test_fixed_workload_smoke(tmp_path: Path) -> None:
    """Train 5000 steps with fixed_workload=True into tmp_path and leave results/models untouched."""
    models_dir = Path("results/models")
    before = sha256_models(models_dir)

    model_path = train_robust(
        algo="ppo",
        variant="base",
        seed=0,
        timesteps=5000,
        out_dir=tmp_path,
        fixed_workload=True,
    )

    after = sha256_models(models_dir)
    assert after == before, "Fixed-workload smoke training changed results/models"

    assert model_path == tmp_path / "models" / "ppo_seed0_fixed300k.zip"
    assert model_path.exists(), f"Missing model at {model_path}"
    log_path = tmp_path / "logs" / "ppo_seed0_fixed300k.csv"
    assert log_path.exists(), f"Missing log at {log_path}"

    sidecar = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["variant"] == "base"
    assert sidecar["algo"] == "ppo"
    assert sidecar["workload"] == "fixed"
    assert sidecar["num_timesteps"] >= 5000
    assert len(sidecar["config_hash"]) == 64
