"""Autoscaler-style baseline policies."""

from src.baselines.hpa_style import HPAStylePolicy
from src.baselines.predictive import PredictivePolicy
from src.baselines.profile import fit_profile, load_profile
from src.baselines.registry import DEFAULTS, build_baseline
from src.baselines.scheduled import ScheduledPolicy
from src.baselines.static import StaticPolicy
from src.baselines.step_scaling import StepScalingPolicy
from src.baselines.target_tracking import TargetTrackingPolicy

__all__ = [
    "DEFAULTS",
    "HPAStylePolicy",
    "PredictivePolicy",
    "ScheduledPolicy",
    "StaticPolicy",
    "StepScalingPolicy",
    "TargetTrackingPolicy",
    "build_baseline",
    "fit_profile",
    "load_profile",
]
