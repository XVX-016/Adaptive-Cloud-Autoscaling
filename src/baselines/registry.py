"""Registry and factory for autoscaler-style baseline policies."""

from typing import Any

from src.baselines.hpa_style import HPAStylePolicy
from src.baselines.predictive import PredictivePolicy
from src.baselines.profile import load_profile
from src.baselines.scheduled import ScheduledPolicy
from src.baselines.static import StaticPolicy
from src.baselines.step_scaling import StepScalingPolicy
from src.baselines.target_tracking import TargetTrackingPolicy
from src.baselines.threshold_autoscaler import ThresholdAutoscaler

DEFAULTS: dict[str, dict[str, Any]] = {
    "threshold": {
        "up_thr": 0.75,
        "down_thr": 0.30,
        "cooldown": 3,
    },
    "hpa_style": {
        "target_util": 0.6,
        "tolerance": 0.1,
        "stabilization_seconds": 300,
    },
    "target_tracking": {
        "target_util": 0.6,
        "scale_out_cooldown": 1,
        "scale_in_consecutive": 5,
    },
    "step_scaling": {
        "thresholds": [0.55, 0.75, 0.9, 0.3],
        "adjustments": [1, 2, 4, -1],
        "cooldown": 2,
    },
    "static": {
        "n_vms": 6,
    },
    "scheduled": {
        "lead_steps": 3,
        "headroom": 1.2,
        "percentile": 90,
    },
    "predictive": {
        "lead_steps": 3,
        "headroom": 1.2,
        "ewma_alpha": 0.4,
        "percentile": 90,
        "target_util": 0.6,
        "min_ratio": 0.25,
        "max_ratio": 4.0,
    },
}


def build_baseline(
    name: str,
    params: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
) -> Any:
    """Instantiate a baseline policy by name using config and parameter overrides."""
    if name not in DEFAULTS:
        raise ValueError(f"Unknown baseline policy: {name}")

    cfg = config or {}
    env_cfg = cfg.get("env", {})
    min_vms = int(env_cfg.get("min_vms", 1))
    max_vms = int(env_cfg.get("max_vms", 20))
    startup_delay = int(env_cfg.get("startup_delay", 2))

    base_cfg = cfg.get("baselines", {})
    step_seconds = int(base_cfg.get("step_seconds", 60))

    merged: dict[str, Any] = dict(DEFAULTS[name])
    if name in base_cfg and isinstance(base_cfg[name], dict):
        for k, v in base_cfg[name].items():
            if k != "search_ranges":
                merged[k] = v
    if params:
        merged.update(params)

    if name == "threshold":
        return ThresholdAutoscaler(
            up_thr=float(merged["up_thr"]),
            down_thr=float(merged["down_thr"]),
            cooldown=int(merged["cooldown"]),
        )
    if name == "hpa_style":
        stab_steps = max(
            1, int(round(float(merged["stabilization_seconds"]) / max(1, step_seconds)))
        )
        return HPAStylePolicy(
            target_util=float(merged["target_util"]),
            tolerance=float(merged["tolerance"]),
            stabilization_steps=stab_steps,
            startup_delay=startup_delay,
            min_vms=min_vms,
            max_vms=max_vms,
        )
    if name == "target_tracking":
        return TargetTrackingPolicy(
            target_util=float(merged["target_util"]),
            scale_out_cooldown=int(merged["scale_out_cooldown"]),
            scale_in_consecutive=int(merged["scale_in_consecutive"]),
            startup_delay=startup_delay,
            min_vms=min_vms,
            max_vms=max_vms,
        )
    if name == "step_scaling":
        return StepScalingPolicy(
            thresholds=merged["thresholds"],
            adjustments=merged["adjustments"],
            cooldown=int(merged["cooldown"]),
            startup_delay=startup_delay,
            min_vms=min_vms,
            max_vms=max_vms,
        )
    if name in ("scheduled", "predictive"):
        # The profile is fitted on the train workload and is reused for
        # every mode; unseen mode is an out-of-distribution test.
        fitted = profile if profile is not None else load_profile(cfg)
        if name == "scheduled":
            return ScheduledPolicy(
                profile=fitted,
                lead_steps=int(merged["lead_steps"]),
                headroom=float(merged["headroom"]),
                percentile=int(merged["percentile"]),
                startup_delay=startup_delay,
                min_vms=min_vms,
                max_vms=max_vms,
            )
        return PredictivePolicy(
            profile=fitted,
            lead_steps=int(merged["lead_steps"]),
            headroom=float(merged["headroom"]),
            ewma_alpha=float(merged["ewma_alpha"]),
            percentile=int(merged["percentile"]),
            target_util=float(merged["target_util"]),
            vm_capacity=float(env_cfg.get("vm_capacity", 50.0)),
            min_ratio=float(merged["min_ratio"]),
            max_ratio=float(merged["max_ratio"]),
            startup_delay=startup_delay,
            min_vms=min_vms,
            max_vms=max_vms,
        )
    return StaticPolicy(
        n_vms=int(merged["n_vms"]),
        min_vms=min_vms,
        max_vms=max_vms,
    )
