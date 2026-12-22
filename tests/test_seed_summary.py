"""Regression coverage for the ten-seed report."""

from pathlib import Path

import pandas as pd
import pytest

from src.eval.seed_summary import GROUPS, MODES, ten_seed_tables


def test_balanced_report(tmp_path: Path) -> None:
    """Require all model seeds, strict threshold, and reproducible intervals."""
    assert not ten_seed_tables(tmp_path)
    for name, policies in GROUPS.items():
        path = tmp_path / f"study_{name}_0_1_2_3_4_5_6_7_8_9.csv"
        modes = MODES[:2] if name == "standard" else MODES
        rows = [dict(policy=p, mode=m, model_seed=i, sla_violation_pct=i,
                     avg_cost=2, reward_excl_scale=-10)
                for p in policies for m in modes for i in range(10)]
        pd.DataFrame(rows).to_csv(path, index=False)
    lines = ten_seed_tables(tmp_path)
    assert sum("5/10 | 4.50 +/- 2.87" in line for line in lines) == 38
    assert "2.00 +/- 0.00 [2.00, 2.00]" in "\n".join(lines)
    pd.DataFrame(rows[::-1]).to_csv(path, index=False)
    assert lines == ten_seed_tables(tmp_path)
    pd.DataFrame(rows[:-1] + [rows[0]]).to_csv(path, index=False)
    with pytest.raises(ValueError):
        ten_seed_tables(tmp_path)
