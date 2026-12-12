"""Deterministic unit tests for autoscaler-style baseline policies."""

import numpy as np

from src.baselines.hpa_style import HPAStylePolicy
from src.baselines.static import StaticPolicy
from src.baselines.step_scaling import StepScalingPolicy
from src.baselines.target_tracking import TargetTrackingPolicy


def make_obs(
    cpu_util: float,
    active_vms: int,
    min_vms: int = 1,
    max_vms: int = 20,
) -> np.ndarray:
    """Build a normalized 5D observation matching AutoscaleEnv._get_obs()."""
    vm_norm = (active_vms - min_vms) / max(1, max_vms - min_vms)
    return np.array(
        [
            np.clip(cpu_util, 0.0, 1.0),
            0.0,
            np.clip(vm_norm, 0.0, 1.0),
            0.0,
            0.5,
        ],
        dtype=np.float32,
    )


def test_hpa_scale_up_tolerance_and_stabilization() -> None:
    """Test HPA-style scale-up, tolerance deadband, and scale-down window."""
    policy = HPAStylePolicy(target_util=0.6, tolerance=0.1, stabilization_steps=3)
    policy.reset()

    # 4 VMs, cpu 0.9, target 0.6 -> desired 6 -> scale up (2)
    action, _ = policy.predict(make_obs(0.9, 4))
    assert action == 2

    # Within tolerance: |0.63 / 0.6 - 1| = 0.05 <= 0.1 -> no-op (1)
    action, _ = policy.predict(make_obs(0.63, 6))
    assert action == 1

    # CPU drops to 0.2 -> desired 2, but window has [6, 6, 2] -> max=6 -> no-op (1)
    action, _ = policy.predict(make_obs(0.2, 6))
    assert action == 1

    # Next two low steps flush out the 6s: [6, 2, 2] -> still no-op, then [2, 2, 2] -> scale down (0)
    action, _ = policy.predict(make_obs(0.2, 6))
    assert action == 1
    action, _ = policy.predict(make_obs(0.2, 6))
    assert action == 0


def test_hpa_pending_scaleup_blocks_duplicate_request() -> None:
    """A pending HPA-style scale-up must not be requested again."""
    policy = HPAStylePolicy(
        target_util=0.6, tolerance=0.1, stabilization_steps=5, startup_delay=2
    )
    policy.reset()

    # 4 VMs, cpu 0.67 -> desired 5 (one VM short) -> scale up
    assert policy.predict(make_obs(0.67, 4))[0] == 2
    # Next decision: the env has not applied that VM yet -> no second request
    assert policy.predict(make_obs(0.67, 4))[0] == 1
    # The env adds the VM one step after the request, so it is no longer
    # pending. An observation that still shows 4 VMs means it never arrived,
    # so the policy asks again.
    assert policy.predict(make_obs(0.67, 4))[0] == 2

    policy.reset()
    # After reset() the pending history is cleared -> immediate scale-up
    assert policy.predict(make_obs(0.67, 4))[0] == 2


def test_target_tracking_asymmetry_and_cooldown() -> None:
    """Test target-tracking scale-out cooldown and consecutive scale-in."""
    policy = TargetTrackingPolicy(
        target_util=0.6, scale_out_cooldown=2, scale_in_consecutive=3
    )
    policy.reset()

    # Scale out immediately on high CPU, then respect 2-step cooldown
    assert policy.predict(make_obs(0.9, 4))[0] == 2
    assert policy.predict(make_obs(0.9, 4))[0] == 1
    assert policy.predict(make_obs(0.9, 4))[0] == 1
    assert policy.predict(make_obs(0.9, 4))[0] == 2

    # Scale in only after 3 consecutive low steps
    assert policy.predict(make_obs(0.2, 6))[0] == 1
    assert policy.predict(make_obs(0.2, 6))[0] == 1
    assert policy.predict(make_obs(0.2, 6))[0] == 0


def test_target_tracking_pending_scaleup_blocks_duplicate_request() -> None:
    """A pending target-tracking scale-out must not be requested again."""
    policy = TargetTrackingPolicy(
        target_util=0.6,
        scale_out_cooldown=0,
        scale_in_consecutive=3,
        startup_delay=2,
    )
    policy.reset()

    # 4 VMs, cpu 0.67 -> desired 5 (one VM short) -> scale out
    assert policy.predict(make_obs(0.67, 4))[0] == 2
    # Pending request already covers the shortfall -> no-op
    assert policy.predict(make_obs(0.67, 4))[0] == 1

    policy.reset()
    assert policy.predict(make_obs(0.67, 4))[0] == 2


def test_step_scaling_queue_and_cooldown() -> None:
    """Test step-scaling queues +2 as two scale-up actions and respects cooldown."""
    policy = StepScalingPolicy(
        thresholds=[0.55, 0.75, 0.9, 0.3],
        adjustments=[1, 2, 4, -1],
        cooldown=2,
    )
    policy.reset()

    # CPU 0.80 >= up2 (0.75) -> queues +2 as two consecutive scale-up (2) actions
    assert policy.predict(make_obs(0.80, 4))[0] == 2
    assert policy.predict(make_obs(0.80, 4))[0] == 2

    # Cooldown of 2 steps after queue drains
    assert policy.predict(make_obs(0.80, 6))[0] == 1
    assert policy.predict(make_obs(0.80, 6))[0] == 1
    assert policy.predict(make_obs(0.80, 6))[0] == 2


def test_step_scaling_pending_scaleup_blocks_duplicate_request() -> None:
    """A pending step-scaling scale-up must not be requested again."""
    policy = StepScalingPolicy(
        thresholds=[0.55, 0.75, 0.9, 0.3],
        adjustments=[1, 2, 4, -1],
        cooldown=0,
        startup_delay=2,
    )
    policy.reset()

    # CPU 0.60 >= up1 (0.55) -> +1 VM
    assert policy.predict(make_obs(0.60, 4))[0] == 2
    # Pending request already covers the +1 step -> no-op
    assert policy.predict(make_obs(0.60, 4))[0] == 1

    policy.reset()
    assert policy.predict(make_obs(0.60, 4))[0] == 2


def test_static_policy_reaches_target_and_stays() -> None:
    """Test static policy moves to n_vms and then no-ops."""
    policy = StaticPolicy(n_vms=4)
    policy.reset()

    assert policy.predict(make_obs(0.5, 2))[0] == 2
    assert policy.predict(make_obs(0.5, 3))[0] == 2
    assert policy.predict(make_obs(0.5, 4))[0] == 1
    assert policy.predict(make_obs(0.9, 4))[0] == 1
    assert policy.predict(make_obs(0.1, 5))[0] == 0
