import dataclasses

import numpy as np
import pinocchio as pin
import pytest

from gear_sonic.utils.vla_adapter.canonical_types import (
    CanonicalArmTarget,
    CanonicalBimanualChunk,
    arm_target_to_se3,
    matrix_to_rot6d,
    rot6d_to_matrix,
    se3_to_arm_target,
    validate_chunk,
)


def _target(grip=0.5):
    return CanonicalArmTarget(
        pos_m=np.array([0.1, 0.2, 0.3]),
        rot6d=matrix_to_rot6d(np.eye(3)),
        grip_closed=grip,
    )


def make_chunk(mutate=None):
    left = [_target(), _target()]
    right = [_target(), _target()]
    dt = 0.05
    created = 1.0
    if mutate == "nan_pos":
        left[1] = dataclasses.replace(left[1], pos_m=np.array([np.nan, 0.0, 0.0]))
    elif mutate == "inf_pos":
        left[1] = dataclasses.replace(left[1], pos_m=np.array([np.inf, 0.0, 0.0]))
    elif mutate == "nan_created":
        created = float("nan")
    elif mutate == "inf_created":
        created = float("inf")
    elif mutate == "empty":
        left, right = [], []
    elif mutate == "len_mismatch":
        right = right[:1]
    elif mutate == "bad_dt":
        dt = 0.0
    elif mutate == "grip_out_of_range":
        right[0] = dataclasses.replace(right[0], grip_closed=1.5)
    elif mutate == "bad_rot6d":
        left[0] = dataclasses.replace(left[0], rot6d=np.zeros(6))
    return CanonicalBimanualChunk(
        created_monotonic_s=created,
        step_dt_s=dt,
        frame_convention="g1_pelvis",
        left=left,
        right=right,
    )


def test_rot6d_roundtrip():
    R = pin.rpy.rpyToMatrix(0.3, -0.5, 1.1)
    np.testing.assert_allclose(rot6d_to_matrix(matrix_to_rot6d(R)), R, atol=1e-9)


def test_matrix_to_rot6d_is_column_concat():
    R = pin.rpy.rpyToMatrix(0.3, -0.5, 1.1)
    np.testing.assert_allclose(matrix_to_rot6d(R), np.concatenate([R[:, 0], R[:, 1]]))


def test_rot6d_unnormalized_input_is_orthonormalized():
    R = rot6d_to_matrix(np.array([2.0, 0, 0, 0.5, 3.0, 0]))
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) > 0.999


@pytest.mark.parametrize("bad", [np.zeros(6), np.array([1.0, 0, 0, 2.0, 0, 0])])
def test_rot6d_degenerate_raises(bad):
    with pytest.raises(ValueError):
        rot6d_to_matrix(bad)


def test_se3_roundtrip():
    R = pin.rpy.rpyToMatrix(0.3, -0.5, 1.1)
    t = CanonicalArmTarget(np.array([0.1, -0.2, 0.3]), matrix_to_rot6d(R), 0.25)
    T = arm_target_to_se3(t)
    assert T.shape == (4, 4)
    np.testing.assert_allclose(T[:3, 3], t.pos_m)
    np.testing.assert_allclose(T[:3, :3], R, atol=1e-9)
    back = se3_to_arm_target(T, 0.25)
    np.testing.assert_allclose(back.pos_m, t.pos_m)
    np.testing.assert_allclose(back.rot6d, t.rot6d, atol=1e-9)
    assert back.grip_closed == 0.25


def test_types_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        make_chunk().step_dt_s = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        _target().grip_closed = 0.0


def test_validate_chunk_accepts_valid():
    validate_chunk(make_chunk())


@pytest.mark.parametrize(
    "mutate",
    ["nan_pos", "inf_pos", "nan_created", "inf_created", "empty", "len_mismatch", "bad_dt", "grip_out_of_range", "bad_rot6d"],
)
def test_validate_chunk_rejects(mutate):
    with pytest.raises(ValueError):
        validate_chunk(make_chunk(mutate))
