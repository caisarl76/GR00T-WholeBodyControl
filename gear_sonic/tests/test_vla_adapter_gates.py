import math

import numpy as np
import pinocchio as pin
import pytest

from gear_sonic.utils.vla_adapter.gates import ReachGate, hands_too_close, pose_error


def test_gate_levels():
    g = ReachGate()
    assert g.update(0.01, 0.0) == "ok"
    assert g.update(0.05, 0.0) == "warn"
    assert g.update(0.0, math.radians(25)) == "warn"


def test_hold_needs_ten_consecutive_frames():
    g = ReachGate()
    for _ in range(9):
        assert g.update(0.12, 0.0) == "warn"
    assert g.update(0.02, 0.0) == "ok"  # streak is broken
    for _ in range(9):
        assert g.update(0.12, 0.0) == "warn"
    assert g.update(0.12, 0.0) == "hold"


def test_reset_clears_streak():
    g = ReachGate()
    for _ in range(9):
        g.update(0.12, 0.0)
    g.reset()
    assert g.update(0.12, 0.0) == "warn"


def test_hands_too_close():
    assert hands_too_close(np.zeros(3), np.array([0.0, 0.07, 0.0]))
    assert not hands_too_close(np.zeros(3), np.array([0.0, 0.09, 0.0]))


def test_pose_error_values():
    T = np.eye(4)
    T[:3, 3] = [0.03, 0.04, 0.0]
    T[:3, :3] = pin.rpy.rpyToMatrix(0, 0, 0.5)
    e_p, e_r = pose_error(np.eye(4), T)
    assert e_p == pytest.approx(0.05) and e_r == pytest.approx(0.5)


def test_non_finite_input_fails_safe():
    g = ReachGate()
    for _ in range(9):
        assert g.update(0.5, 0.0) == "warn"
    assert g.update(float("nan"), float("nan")) == "hold"
    assert g.update(0.5, 0.0) == "hold"  # streak was not forgotten
    assert ReachGate().update(0.0, float("inf")) == "hold"
    assert hands_too_close(np.zeros(3), np.array([float("nan"), 0.0, 0.0]))
