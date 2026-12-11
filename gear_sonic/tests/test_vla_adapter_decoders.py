import numpy as np
import pinocchio as pin
import pytest
from scipy.spatial.transform import Rotation

from gear_sonic.utils.vla_adapter.canonical_types import (
    CanonicalArmTarget,
    CanonicalBimanualChunk,
    arm_target_to_se3,
    matrix_to_rot6d,
    validate_chunk,
)
from gear_sonic.utils.vla_adapter.chunk_scheduler import TargetPair
from gear_sonic.utils.vla_adapter.decoders.r2si_primitives import (
    grip,
    move_ee,
    move_tcp,
    rotate_ee,
    shift_ee,
    wait,
)
from gear_sonic.utils.vla_adapter.decoders.xvla_ee6d import (
    apply_delta_chunk,
    decode_xvla_ee6d,
    matrix_to_xvla_rot6d,
)


def _T(xyz, yaw=0.0):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    T[:3, 3] = xyz
    return T


POSE_A = TargetPair(_T([0.3, 0.2, 0.1], 0.2), _T([0.3, -0.2, 0.1], -0.2), 0.0, 0.0)


def test_xvla_layout_and_binary_grip():
    raw = np.zeros((30, 20)); raw[:, 3:9] = raw[:, 13:19] = [1, 0, 0, 1, 0, 0]
    raw[:, 0:3] = [0.1, 0.2, 0.3]; raw[:, 10:13] = [0.4, 0.5, 0.6]; raw[:, 9] = 0.8; raw[:, 19] = 0.2
    c = decode_xvla_ee6d(raw, created_monotonic_s=1.0, step_dt_s=1 / 15, pose_mode="absolute")
    assert len(c.left) == len(c.right) == 30 and c.frame_convention == "source_base"
    np.testing.assert_allclose(c.left[0].pos_m, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(c.right[0].pos_m, [0.4, 0.5, 0.6])
    assert c.left[0].grip_closed == 1.0 and c.right[0].grip_closed == 0.0


def test_xvla_rot6d_is_row_major():
    R = pin.rpy.rpyToMatrix(0.3, -0.5, 1.1)  # asymmetric: reading it column-major would be wrong
    raw = np.zeros((30, 20)); raw[:, 3:9] = raw[:, 13:19] = R[:, :2].reshape(6)
    c = decode_xvla_ee6d(raw, created_monotonic_s=0.0, step_dt_s=1 / 15, pose_mode="absolute")
    np.testing.assert_allclose(arm_target_to_se3(c.left[0])[:3, :3], R, atol=1e-9)
    np.testing.assert_allclose(arm_target_to_se3(c.right[0])[:3, :3], R, atol=1e-9)
    np.testing.assert_allclose(matrix_to_xvla_rot6d(R), R[:, :2].reshape(6))


def test_xvla_polarity_flag():
    raw = np.zeros((30, 20)); raw[:, 3:9] = raw[:, 13:19] = [1, 0, 0, 1, 0, 0]
    raw[:, 9] = 0.8; raw[:, 19] = 0.2
    c = decode_xvla_ee6d(
        raw, created_monotonic_s=0.0, step_dt_s=1 / 15, pose_mode="absolute",
        grip_one_means_closed=False,
    )
    assert c.left[0].grip_closed == 0.0 and c.right[0].grip_closed == 1.0
    c = decode_xvla_ee6d(
        raw, created_monotonic_s=0.0, step_dt_s=1 / 15, pose_mode="absolute",
        grip_binary=False, grip_one_means_closed=False,
    )
    assert c.left[0].grip_closed == pytest.approx(0.2) and c.right[0].grip_closed == pytest.approx(0.8)


def test_xvla_delta_mode_frame_convention():
    raw = np.zeros((30, 20)); raw[:, 3:9] = raw[:, 13:19] = [1, 0, 0, 1, 0, 0]
    c = decode_xvla_ee6d(raw, created_monotonic_s=0.0, step_dt_s=1 / 15, pose_mode="delta_chunk_start")
    assert c.frame_convention == "ee_delta_chunk_start"


@pytest.mark.parametrize("bad", [np.zeros((30, 14)), np.full((30, 20), np.nan), np.zeros((0, 20))])
def test_xvla_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        decode_xvla_ee6d(bad, created_monotonic_s=0.0, step_dt_s=1 / 30, pose_mode="absolute")


def test_apply_delta_chunk_composes_from_start_pose():
    dR = Rotation.from_euler("x", 0.4).as_matrix()
    arm = lambda p, R: CanonicalArmTarget(np.array(p), matrix_to_rot6d(R), 0.5)
    chunk = CanonicalBimanualChunk(
        0.0, 1 / 15, "ee_delta_chunk_start",
        [arm([0.01, 0, 0], np.eye(3)), arm([0, 0, 0], dR)],
        [arm([0.01, 0, 0], np.eye(3)), arm([0, 0, 0], dR)],
    )
    out = apply_delta_chunk(chunk, POSE_A.left, POSE_A.right)
    assert out.frame_convention == "source_base" and out.step_dt_s == chunk.step_dt_s
    T0 = arm_target_to_se3(out.left[0])
    np.testing.assert_allclose(T0[:3, 3], POSE_A.left[:3, 3] + [0.01, 0, 0], atol=1e-9)
    np.testing.assert_allclose(T0[:3, :3], POSE_A.left[:3, :3], atol=1e-9)
    T1 = arm_target_to_se3(out.right[1])
    np.testing.assert_allclose(T1[:3, :3], POSE_A.right[:3, :3] @ dR, atol=1e-9)
    assert out.left[0].grip_closed == 0.5
    with pytest.raises(ValueError):
        apply_delta_chunk(out, POSE_A.left, POSE_A.right)


def test_move_tcp_respects_speed_limits_and_reaches_target():
    target = POSE_A.left.copy(); target[:3, 3] += [0.30, 0, 0]
    c = move_tcp(POSE_A, "left", target, now=0.0)
    p = np.array([t.pos_m for t in c.left])
    assert np.max(np.linalg.norm(np.diff(p, axis=0), axis=1)) / 0.02 <= 0.15 + 1e-6
    np.testing.assert_allclose(p[-1], target[:3, 3], atol=1e-6)
    np.testing.assert_allclose(p[0], POSE_A.left[:3, 3], atol=1e-9)
    # Pin the profile: 0.30 m -> T = 0.30/0.15 + 0.2 = 2.2 s = 110 steps (+ start pose).
    assert len(c.left) == 111
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) / 0.02
    assert v.max() == pytest.approx(0.15, abs=1e-3)  # reaches the limit
    assert v[0] < 0.15 / 10  # ramps up: a linear t/T profile would start at 0.136
    assert v[-1] < 0.15 / 10  # and ramps down
    assert c.step_dt_s == 0.02 and c.frame_convention == "g1_pelvis"
    assert all(np.allclose(t.pos_m, POSE_A.right[:3, 3]) for t in c.right)  # other arm holds


def test_move_ee_applies_wrist_to_tcp_offset():
    off = _T([0.05, 0.02, 0.1], 0.4)  # catches off @ wrist
    wrist = _T([0.4, 0.2, 0.1], 0.3)  # (z-only rotations alone would commute)
    c = move_ee(POSE_A, "left", wrist, off, now=0.0)
    np.testing.assert_allclose(arm_target_to_se3(c.left[-1]), wrist @ off, atol=1e-6)


def test_shift_ee_keeps_orientation():
    c = shift_ee(POSE_A, "right", np.array([0.1, 0, 0]), now=0.0)  # catches EE-frame shift
    T = arm_target_to_se3(c.right[-1])
    np.testing.assert_allclose(T[:3, 3], POSE_A.right[:3, 3] + [0.1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(T[:3, :3], POSE_A.right[:3, :3], atol=1e-6)


def test_rotate_ee_keeps_tcp_position_and_limits_angular_speed():
    rv = np.array([0.5, 0.0, 0.9])  # non-z: catches body-axis rotation R0 @ R(rv)
    c = rotate_ee(POSE_A, "left", rv, now=0.0)
    Ts = [arm_target_to_se3(t) for t in c.left]
    for T in Ts:
        np.testing.assert_allclose(T[:3, 3], POSE_A.left[:3, 3], atol=1e-9)
    np.testing.assert_allclose(
        Ts[-1][:3, :3], Rotation.from_rotvec(rv).as_matrix() @ POSE_A.left[:3, :3], atol=1e-6
    )
    steps = [
        Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude() for a, b in zip(Ts[:-1], Ts[1:])
    ]
    assert max(steps) / 0.02 <= 0.8 + 1e-6


def test_grip_ramps_linearly_and_keeps_pose():
    c = grip(POSE_A, "left", 1.0, now=0.0, duration_s=0.5)
    g = np.array([t.grip_closed for t in c.left])
    assert g[0] == 0.0 and g[-1] == 1.0 and np.all(np.diff(g) > 0)
    np.testing.assert_allclose(np.diff(g), np.diff(g)[0])
    assert all(np.allclose(t.pos_m, POSE_A.left[:3, 3]) for t in c.left)
    assert all(t.grip_closed == 0.0 for t in c.right)


def test_wait_holds_pose_for_duration():
    c = wait(POSE_A, 1.0, now=0.0)
    assert len(c.left) == len(c.right) == 50
    assert all(np.allclose(t.pos_m, POSE_A.left[:3, 3]) for t in c.left)


def test_rotate_ee_rejects_rotvec_over_pi():
    # Catches silently taking the short way round (3.5 rad about +z would turn -z).
    with pytest.raises(ValueError):
        rotate_ee(POSE_A, "left", np.array([0.0, 0.0, 3.5]), now=0.0)
    with pytest.raises(ValueError):  # NaN must not reach the solver
        rotate_ee(POSE_A, "left", np.array([np.nan, 0.0, 0.0]), now=0.0)


@pytest.mark.parametrize(
    "call",
    [
        lambda: move_tcp(POSE_A, "Left", POSE_A.left, 0.0),
        lambda: grip(POSE_A, "both", 1.0, 0.0),
        lambda: shift_ee(POSE_A, "r", np.zeros(3), 0.0),
        lambda: decode_xvla_ee6d(
            np.zeros((3, 20)), created_monotonic_s=0.0, step_dt_s=1 / 15, pose_mode="abs"
        ),
    ],
)
def test_unknown_side_or_pose_mode_raises(call):
    # Catches an unknown side/pose_mode silently meaning "right"/"delta".
    with pytest.raises(ValueError):
        call()


def test_grip_and_wait_reject_bad_values():
    with pytest.raises(ValueError):
        grip(POSE_A, "left", 1.5, now=0.0)
    with pytest.raises(ValueError):
        grip(POSE_A, "left", -0.1, now=0.0)
    for d in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            grip(POSE_A, "left", 1.0, now=0.0, duration_s=d)
    with pytest.raises(ValueError):
        wait(POSE_A, 0.0, now=0.0)


def test_grip_ramp_stays_in_range_and_ends_exact():
    # Catches float overshoot of the lerp (breaks validate_chunk) and an inexact last step.
    rng = np.random.default_rng(0)
    for g0 in rng.random(300):
        pose = TargetPair(POSE_A.left, POSE_A.right, float(g0), 0.0)
        for closed in (0.0, 1.0):
            c = grip(pose, "left", closed, now=0.0)
            g = [t.grip_closed for t in c.left]
            assert min(g) >= 0.0 and max(g) <= 1.0 and g[-1] == closed
            validate_chunk(c)
