"""Check the published ten-seed results directly against the experiment logs."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def test_table_eight_against_logs() -> None:
    """Recompute each count, mean, population SD and percentile interval."""
    groups = defaultdict(dict)
    for run in ("standard", "ppo", "dqn"):
        path = Path(f"results/logs/study_{run}_0_1_2_3_4_5_6_7_8_9.csv")
        with path.open(encoding="utf8") as stream:
            for row in csv.DictReader(stream):
                group = groups[row["mode"], row["policy"]]
                seed = int(row["model_seed"])
                assert seed not in group
                group[seed] = row

    source = Path("docs/report_tables.md").read_text(encoding="utf8")
    table = source.split("## Table 8:")[1].split("## Appendix")[0]
    indices = np.random.default_rng(20261222).integers(10, size=(10000, 10))
    assert len(groups) == 38
    for section in table.split("### ")[1:]:
        mode = section.splitlines()[0]
        for line in section.splitlines():
            if not line.startswith(("| PPO", "| DQN")):
                continue
            policy, passed, *cells = line.strip("| ").split(" | ")
            group = groups.pop((mode, policy))
            assert sorted(group) == list(range(10))
            for key, cell in zip(("sla_violation_pct", "reward_excl_scale", "avg_cost"),
                                 cells, strict=True):
                values = np.array([float(group[i][key]) for i in range(10)])
                if key == "sla_violation_pct":
                    assert passed == f"{sum(values < 5)}/10"
                    if mode == "train" and policy == "PPO_nosafety":
                        assert sum(values > 5) == 6
                low, high = np.percentile(values[indices].mean(axis=1), [2.5, 97.5])
                expected = f"{values.mean():.2f} +/- {values.std(ddof=0):.2f} [{low:.2f}, {high:.2f}]"
                assert cell == expected, (mode, policy, key)
    assert not groups


def test_report_is_current() -> None:
    """Keep the registration abstract, analysis and unedited source tables together."""
    from scripts.make_report import build_report, render

    source = Path("docs/report_tables.md").read_text(encoding="utf8")
    report = Path("docs/REPORT.md").read_text(encoding="utf8")
    assert report == render(source)
    tables = source[source.index("## Table 8:"):]
    assert report.count(tables) == 1
    main, shadow = report.split("## Appendix B. Kubernetes shadow experiment")
    assert main.rstrip().endswith(tables.rstrip())
    assert "Kubernetes" not in main
    assert "Timing during latency violations" in shadow
    raw = Path("docs/report_tables.md").read_bytes()
    assert build_report().count(raw[raw.index(b"## Table 8:"):]) == 1
