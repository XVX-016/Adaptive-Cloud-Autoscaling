"""Require no-time parity on any machine with the training checkpoint."""

from pathlib import Path
import pytest

from k8s.export_shadow import check_parity


def test_shadow(tmp_path: Path) -> None:
    """Compare 2,000 no-time actions using the deployment exporter."""
    if not Path("results/models/ppo_seed0_rand_no_time.zip").exists():
        pytest.skip("Local model archive absent")
    assert check_parity(tmp_path) == 2000
