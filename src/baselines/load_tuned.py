"""Loader for the tuned threshold autoscaler baseline."""

import json
from pathlib import Path
from typing import Any

from src.baselines.threshold_autoscaler import ThresholdAutoscaler


def load_tuned_baseline(
    config: dict[str, Any] | None = None,
    path: str | Path = "results/logs/best_baseline.json",
) -> ThresholdAutoscaler:
    """Load tuned ThresholdAutoscaler parameters from results/logs/best_baseline.json."""
    _ = config
    json_path = Path(path)
    if not json_path.exists():
        raise FileNotFoundError(
            f"Tuned baseline file not found at '{json_path}'. "
            "Run python -m src.baselines.tune_all first to generate it."
        )

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return ThresholdAutoscaler(
        up_thr=float(data["scale_up_threshold"]),
        down_thr=float(data["scale_down_threshold"]),
        cooldown=int(data["cooldown_steps"]),
    )
