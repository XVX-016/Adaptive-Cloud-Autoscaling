"""Regression tests for the stretch evaluation contract."""

from pathlib import Path

import pandas as pd
import pytest

from scripts import make_report_tables as tables
from src.eval import lagrangian_eval as final
from src.eval.lagrangian_tune import GRID, TRAIN_SEEDS, TUNE_EVAL_SEEDS, select_eta
from src.eval.dqn_robust_eval import _model_paths


def test_registered_selection() -> None:
    """Require complete grid, strict limit, fallback, and no arbitrary tie break."""
    assert TUNE_EVAL_SEEDS == list(range(13, 30))
    frame = pd.DataFrame([
        dict(tag=tag, model_seed=seed, sla_violation_pct=float(i), avg_cost=4-i)
        for i, tag in enumerate(GRID) for seed in TRAIN_SEEDS
    ])
    assert select_eta(frame)[0] == 100
    frame.loc[9, "sla_violation_pct"] = 5
    assert select_eta(frame)[0] == 25
    frame.sla_violation_pct += 6
    assert select_eta(frame)[0] == 1
    with pytest.raises(ValueError):
        select_eta(frame.iloc[1:])
    frame.sla_violation_pct = 6
    with pytest.raises(ValueError, match="tie"):
        select_eta(frame)


def test_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise both generators using temporary fixtures with the actual v2 schema."""
    source = pd.read_csv(tables.LOGS_DIR / "robust_comparison_v2.csv")
    monkeypatch.setattr(tables, "LOGS_DIR", tmp_path)
    source.to_csv(tmp_path / "robust_comparison_v2.csv", index=False)
    rows = []
    for mode in ("train", "unseen", "shift_a", "shift_b"):
        for seed in range(5):
            rows.append(dict(mode=mode, model_seed=seed, sla_violation_pct=seed+1,
                             final_lambda=seed, avg_cost=1, reward_excl_scale=-1))
    pd.DataFrame(rows).to_csv(tmp_path / "lagrangian_comparison.csv", index=False)
    table = tables._build_table6_lagrangian()
    assert sum("PPO_lagrangian | 4/5" in line for line in table) == 4
    assert any("shift_a | PPO_fixed300k" in line for line in table)
    controls = source[source.policy.isin(["PPO_fixed300k", "PPO_rand_base",
                                          "PPO_rand_plus", "PPO_rand_no_time"])].copy()
    controls.policy = controls.policy.str.replace("PPO", "DQN")
    controls.rename(columns={"n": "n_seeds", "seeds_under_sla": "seeds_under_5"}).to_csv(
        tmp_path / "robust_comparison_dqn.csv", index=False)
    assert sum("DQN_fixed300k" in line for line in tables._build_table7_dqn_robust()) == 4
    assert _model_paths("fixed300k", [4])[0].name == "dqn_seed4_fixed300k.zip"


def test_final_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the real evaluation signature and observation dimensions with a stub policy."""
    class Hold:
        def predict(self, obs: object, deterministic: bool) -> tuple[int, None]:
            """Verify the plus observation and choose hold."""
            assert deterministic and len(obs) == 9
            return 1, None

    for seed in range(5):
        (tmp_path / f"ppo_seed{seed}_lagrangian_final.json").write_text('{"final_lambda":0}')
    monkeypatch.setattr(final, "assert_full_models", lambda paths, min_timesteps: None)
    monkeypatch.setattr(final.PPO, "load", lambda path, device: Hold())
    monkeypatch.setattr(final, "EVAL_SEEDS", [42])
    df = final.evaluate_lagrangian(tmp_path, tmp_path / "test.csv")
    assert len(df) == 20
    assert set(df["mode"]) == {"train", "unseen", "shift_a", "shift_b"}


def test_runner_plan(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """A dry run must never invoke training."""
    from scripts import stretch_runs as runner

    monkeypatch.setattr(runner.sys, "argv", ["stretch_runs"])
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected launch"))
    runner.main()
    plan = capsys.readouterr().out
    assert plan.count("src.agents.train_lagrangian") == 17
    assert plan.count("src.agents.train_robust_all") == 4
    assert "--fixed-workload --seeds 0 1 2 3 4" in plan


def test_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Write criteria only in an isolated temporary fixture and check boundaries."""
    from scripts import stretch_runs as runner

    monkeypatch.setattr(runner, "LOGS", runner.LOGS.resolve())
    monkeypatch.chdir(tmp_path)
    plan = Path("docs/EXPERIMENT_PLAN.md")
    plan.parent.mkdir()
    plan.write_text("original")
    path = tmp_path / "fixture.csv"
    pd.DataFrame([
        dict(mode=mode, model_seed=seed, sla_violation_pct=5 if seed == 0 else 0,
             reward_excl_scale=-4057.60, avg_cost=1)
        for mode in ("train", "unseen", "shift_a", "shift_b") for seed in range(5)
    ]).to_csv(path, index=False)
    runner.record_results(path)
    runner.record_results(path)
    report = plan.read_text()
    assert report.startswith("original") and report.count("## Results 3") == 1
    assert "(a) not met" in report and "(b) met" in report
