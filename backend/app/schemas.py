"""Pydantic schemas for the RL-Autoscaler FastAPI backend."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

VALID_POLICIES = (
    "dqn",
    "ppo",
    "dqn_stable",
    "ppo_stable",
    "threshold",
    "threshold_stable",
)


class SimulateRequest(BaseModel):
    """Request body for POST /api/simulate."""

    mode: Literal["train", "unseen"] = "train"
    seed: int = Field(default=100, ge=0, le=1_000_000)
    policies: list[str] = Field(min_length=1, max_length=len(VALID_POLICIES))

    @field_validator("policies")
    @classmethod
    def validate_policies(cls, v: list[str]) -> list[str]:
        """Ensure all requested policies are valid and unique."""
        invalid = [p for p in v if p not in VALID_POLICIES]
        if invalid:
            raise ValueError(
                f"Invalid policies: {invalid}. Valid options: {list(VALID_POLICIES)}"
            )
        return list(dict.fromkeys(v))


class ReplayRequest(BaseModel):
    """Request body for POST /api/replay."""

    load: list[float] = Field(min_length=1, max_length=5000)
    policies: list[str] = Field(min_length=1, max_length=len(VALID_POLICIES))
    scale_mode: Literal["mean", "peak", "percentile", "none"] = "peak"

    @field_validator("policies")
    @classmethod
    def validate_policies(cls, v: list[str]) -> list[str]:
        """Ensure all requested policies are valid and unique."""
        invalid = [p for p in v if p not in VALID_POLICIES]
        if invalid:
            raise ValueError(
                f"Invalid policies: {invalid}. Valid options: {list(VALID_POLICIES)}"
            )
        return list(dict.fromkeys(v))

    @field_validator("load")
    @classmethod
    def validate_load(cls, v: list[float]) -> list[float]:
        """Ensure load values are finite and non-negative."""
        if any(x < 0 for x in v):
            raise ValueError("Load values must be non-negative.")
        return v


class SummaryMetrics(BaseModel):
    """Episode summary metrics for a single policy."""

    total_cost: float
    avg_cost: float
    avg_latency: float
    sla_violation_pct: float
    scaling_actions: int
    scale_flips: int
    reward_excl_scale: float


class PolicyRollout(BaseModel):
    """Per-step arrays and summary metrics for a single policy."""

    load: list[float]
    vm_count: list[int]
    latency: list[float]
    cost: list[float]
    sla_violation: list[int]
    action: list[int]
    summary: SummaryMetrics
    summary_excl_warmup: SummaryMetrics | None = None


class SimulationResponse(BaseModel):
    """Response body for /api/simulate and /api/replay."""

    results: dict[str, PolicyRollout]
