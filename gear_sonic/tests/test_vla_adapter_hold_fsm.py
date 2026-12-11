import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gear_sonic.utils.vla_adapter.canonical_types import (
    CanonicalArmTarget,
    CanonicalBimanualChunk,
    arm_target_to_se3,
    se3_to_arm_target,
)
from gear_sonic.utils.vla_adapter.chunk_scheduler import (
    AdapterState,
    ChunkScheduler,
    TargetPair,
)


def _T(xyz, yaw=0.0):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    T[:3, 3] = xyz
    return T


POSE_A = TargetPair(_T([0.3, 0.2, 0.1]), _T([0.3, -0.2, 0.1]), 0.0, 0.0)
POSE_B = TargetPair(_T([0.5, 0.2, 0.2], 0.5), _T([0.5, -0.2, 0.2], -0.5), 1.0, 1.0)


def same_pose(tgt, ref, atol=1e-9):
    return (
        tgt is not None
        and np.allclose(tgt.left, ref.left, atol=atol)
        and np.allclose(tgt.right, ref.right, atol=atol)
        and abs(tgt.left_grip - ref.left_grip) <= atol
        and abs(tgt.right_grip - ref.right_grip) <= atol
    )


def _interp(a, b, w):
    # Straight-line reference: position lerp, yaw lerp (rotations are z-only here).
    T = np.eye(4)
    T[:3, 3] = (1 - w) * a[:3, 3] + w * b[:3, 3]
    ya = Rotation.from_matrix(a[:3, :3]).as_euler("xyz")[2]
    yb = Rotation.from_matrix(b[:3, :3]).as_euler("xyz")[2]
    T[:3, :3] = Rotation.from_euler("z", (1 - w) * ya + w * yb).as_matrix()
    return T


def straight_chunk(t0, start=POSE_A, end=POSE_B, steps=30, dt=1 / 30, frame="g1_pelvis"):
    left, right = [], []
    for k in range(steps):
        w = k / (steps - 1)
        left.append(se3_to_arm_target(_interp(start.left, end.left, w), (1 - w) * start.left_grip + w * end.left_grip))
        right.append(se3_to_arm_target(_interp(start.right, end.right, w), (1 - w) * start.right_grip + w * end.right_grip))
    return CanonicalBimanualChunk(t0, dt, frame, left, right)


def nan_chunk(t0):
    c = straight_chunk(t0)
    bad = CanonicalArmTarget(np.array([np.nan, 0, 0]), c.left[3].rot6d, 0.0)
    return CanonicalBimanualChunk(t0, c.step_dt_s, c.frame_convention, c.left[:3] + [bad] + c.left[4:], c.right)


def pose_at(chunk, k):
    l, r = chunk.left[k], chunk.right[k]
    return TargetPair(arm_target_to_se3(l), arm_target_to_se3(r), l.grip_closed, r.grip_closed)


def test_unseeded_emits_nothing_and_rejects_chunks():
    s = ChunkScheduler()
    assert s.step(0.0) == (AdapterState.IDLE_UNSEEDED, None)
    assert s.push_chunk(straight_chunk(t0=0.0), now=0.0) is False


def test_feedback_seeds_hold_at_current_pose():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    state, tgt = s.step(0.02)
    assert state is AdapterState.HOLD and same_pose(tgt, POSE_A)


def test_chunk_ramps_then_tracks_then_holds_last():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    chunk = straight_chunk(t0=0.0, start=POSE_A, end=POSE_B, steps=30, dt=1 / 30)  # 1 s
    assert s.push_chunk(chunk, now=0.0)
    states, t = [], 0.0
    while t < 1.5:
        s.on_feedback(t, POSE_A); st, tgt = s.step(t); states.append(st); t += 0.02
    assert states[1] is AdapterState.RAMP_TO_TRACK and AdapterState.TRACKING in states
    assert states[-1] is AdapterState.HOLD and same_pose(tgt, POSE_B)


def test_no_step_exceeds_speed_of_chunk_plus_blend():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    # Chunk starts 5 cm away from the held pose and barely moves.
    far = TargetPair(_T([0.35, 0.2, 0.1]), _T([0.35, -0.2, 0.1]), 0.0, 0.0)
    far_end = TargetPair(_T([0.36, 0.2, 0.1]), _T([0.36, -0.2, 0.1]), 0.0, 0.0)
    assert s.push_chunk(straight_chunk(t0=0.0, start=far, end=far_end), now=0.0)
    prev, t, worst = None, 0.0, 0.0
    while t < 0.5:
        s.on_feedback(t, POSE_A)
        _, tgt = s.step(t)
        if prev is not None:
            worst = max(worst, np.linalg.norm(tgt.left[:3, 3] - prev.left[:3, 3]),
                        np.linalg.norm(tgt.right[:3, 3] - prev.right[:3, 3]))
        prev, t = tgt, t + 0.02
    assert worst < 0.01


def test_latency_skip():
    s = ChunkScheduler(blend_s=0.0); s.on_feedback(0.0, POSE_A)
    chunk = straight_chunk(t0=0.0, start=POSE_A, end=POSE_B, steps=30, dt=1 / 30)
    assert s.push_chunk(chunk, now=0.5)  # 0.5 s late -> k_start = 15
    s.on_feedback(0.5, POSE_A); _, tgt = s.step(0.5)
    assert same_pose(tgt, pose_at(chunk, 15), atol=1e-6)


def test_chunk_older_than_its_length_is_dropped():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(t0=0.0, steps=30, dt=1 / 30), now=1.2) is False
    s.on_feedback(1.2, POSE_A)
    assert s.step(1.2)[0] is AdapterState.HOLD


def test_nan_chunk_rejected_and_hold_kept():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(nan_chunk(t0=0.0), now=0.0) is False
    s.on_feedback(0.02, POSE_A)
    state, tgt = s.step(0.02)
    assert state is AdapterState.HOLD and same_pose(tgt, POSE_A)


def test_wrong_frame_rejected():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(t0=0.0, frame="source_base"), now=0.0) is False


def test_feedback_loss_goes_to_safe_stop_and_stays():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.step(0.4)[0] is AdapterState.HOLD
    assert s.step(0.6) == (AdapterState.SAFE_STOP, None)
    s.on_feedback(0.7, POSE_A)
    assert s.step(0.7)[0] is AdapterState.SAFE_STOP  # no automatic recovery
    assert s.push_chunk(straight_chunk(t0=0.7), now=0.7) is False


def test_request_stop_from_tracking():
    s = ChunkScheduler(blend_s=0.0); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(t0=0.0), now=0.0)
    s.on_feedback(0.1, POSE_A)
    assert s.step(0.1)[0] is AdapterState.TRACKING
    s.request_stop()
    assert s.step(0.12) == (AdapterState.SAFE_STOP, None)


def test_request_hold_freezes_last_emitted_target():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(t0=0.0), now=0.0)
    t = 0.0
    while t < 0.4:
        s.on_feedback(t, POSE_A); state, last = s.step(t); t += 0.02
    assert state is AdapterState.TRACKING
    s.request_hold()
    for _ in range(3):
        s.on_feedback(t, POSE_A); state, tgt = s.step(t); t += 0.02
        assert state is AdapterState.HOLD and same_pose(tgt, last)


# ---- fix round 1 ----

def _moving_chunk(t0=0.0):
    """0.3 m/s along x (6 mm per 20 ms tick) with a 0.25 rad/s yaw rate, 2 s long."""
    end = TargetPair(_T([0.9, 0.2, 0.1], 0.5), _T([0.9, -0.2, 0.1], -0.5), 1.0, 1.0)
    return straight_chunk(t0, POSE_A, end, steps=60, dt=1 / 30)


def _run(s, t_from, t_to, out):
    t = t_from
    while t < t_to - 1e-9:
        s.on_feedback(t, POSE_A); out.append((t, *s.step(t))); t += 0.02


def _pos_steps(outs):
    return [np.linalg.norm(b[2].left[:3, 3] - a[2].left[:3, 3]) for a, b in zip(outs, outs[1:])]


def _rot_steps(outs):
    return [
        Rotation.from_matrix(a[2].left[:3, :3].T @ b[2].left[:3, :3]).magnitude()
        for a, b in zip(outs, outs[1:])
    ]


def test_stale_feedback_in_tracking_and_ramp_goes_to_safe_stop():
    s = ChunkScheduler(blend_s=0.0); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(0.0), now=0.0)
    s.on_feedback(0.1, POSE_A)
    assert s.step(0.1)[0] is AdapterState.TRACKING
    assert s.step(0.7) == (AdapterState.SAFE_STOP, None)
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(0.0), now=0.0)
    assert s.step(0.02)[0] is AdapterState.RAMP_TO_TRACK
    assert s.step(0.7) == (AdapterState.SAFE_STOP, None)


def test_request_hold_does_not_leave_safe_stop_or_idle():
    s = ChunkScheduler(); s.request_hold()
    assert s.step(0.0) == (AdapterState.IDLE_UNSEEDED, None)
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A); s.request_stop(); s.request_hold()
    assert s.step(0.02) == (AdapterState.SAFE_STOP, None)


def test_request_stop_from_idle_goes_to_safe_stop():
    s = ChunkScheduler(); s.request_stop()
    assert s.step(0.0) == (AdapterState.SAFE_STOP, None)


def test_chunk_switch_in_tracking_has_no_stop_or_overshoot():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    chunk = _moving_chunk()
    assert s.push_chunk(chunk, now=0.0)
    outs = []
    _run(s, 0.0, 0.40, outs)
    assert outs[-1][1] is AdapterState.TRACKING
    assert s.push_chunk(chunk, now=0.40)  # identical chunk pushed again
    _run(s, 0.40, 0.90, outs)
    tail = [o for o in outs if o[0] >= 0.30]
    for d in _pos_steps(tail):
        assert abs(d - 0.006) < 0.0005
    for d in _rot_steps(tail):
        assert abs(d - 0.005) < 0.001  # 0.25 rad/s * 0.02 s
    # first output after the push continues the old motion (one tick from the last emitted)
    assert abs(_pos_steps(outs)[len([o for o in outs if o[0] < 0.40]) - 1] - 0.006) < 0.0005


def test_chunk_from_hold_blends_from_fixed_pose_including_rotation_and_grip():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    const = straight_chunk(0.0, POSE_B, POSE_B)
    assert s.push_chunk(const, now=0.0)
    s.on_feedback(0.075, POSE_A)
    state, tgt = s.step(0.075)  # w = 0.5
    assert state is AdapterState.RAMP_TO_TRACK
    half = np.eye(4)
    half[:3, :3] = Rotation.from_euler("z", 0.25).as_matrix()
    assert np.allclose(tgt.left[:3, :3], half[:3, :3], atol=1e-9)
    assert np.allclose(tgt.left[:3, 3], 0.5 * (POSE_A.left[:3, 3] + POSE_B.left[:3, 3]))
    assert abs(tgt.left_grip - 0.5) < 1e-9 and abs(tgt.right_grip - 0.5) < 1e-9


def test_blend_from_hold_is_smooth_in_position_and_rotation():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(0.0, POSE_B, POSE_B), now=0.0)
    outs = []
    _run(s, 0.0, 0.3, outs)
    assert outs[0][2].left_grip == 0.0  # w = 0: still the held pose
    assert same_pose(outs[0][2], POSE_A)
    assert max(_pos_steps(outs)) < 0.03 and max(_rot_steps(outs)) < 0.1


def test_interpolates_between_chunk_steps():
    s = ChunkScheduler(blend_s=0.0); s.on_feedback(0.0, POSE_A)
    chunk = straight_chunk(0.0, POSE_A, POSE_B)
    now = 0.5 + 0.5 / 30
    assert s.push_chunk(chunk, now=now)
    s.on_feedback(now, POSE_A); _, tgt = s.step(now)
    a, b = pose_at(chunk, 15), pose_at(chunk, 16)
    assert np.allclose(tgt.left[:3, 3], 0.5 * (a.left[:3, 3] + b.left[:3, 3]), atol=1e-9)
    yaw = lambda T: Rotation.from_matrix(T[:3, :3]).as_euler("xyz")[2]
    assert abs(yaw(tgt.left) - 0.5 * (yaw(a.left) + yaw(b.left))) < 1e-9
    assert abs(tgt.left_grip - 0.5 * (a.left_grip + b.left_grip)) < 1e-9


def test_request_hold_in_ramp_freezes_last_emitted_target():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(0.0), now=0.0)
    s.on_feedback(0.04, POSE_A)
    state, last = s.step(0.04)
    assert state is AdapterState.RAMP_TO_TRACK
    s.request_hold()
    for t in (0.06, 0.08, 0.5):
        s.on_feedback(t, POSE_A); state, tgt = s.step(t)
        assert state is AdapterState.HOLD and same_pose(tgt, last)


def test_reject_boundary_uses_greater_equal():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(0.0, steps=30, dt=1 / 30), now=29 / 30) is True
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(0.0, steps=30, dt=1 / 30), now=29.5 / 30) is False


def test_future_stamped_chunk_rejected():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(0.2), now=0.0) is False
    assert s.push_chunk(straight_chunk(0.05), now=0.0) is True


def test_hold_output_does_not_alias_caller_arrays():
    buf = TargetPair(POSE_A.left.copy(), POSE_A.right.copy(), 0.0, 0.0)
    s = ChunkScheduler(); s.on_feedback(0.0, buf)
    buf.left[0, 3] = 9.0  # caller reuses its feedback buffer
    s.on_feedback(0.02, POSE_A)
    _, tgt = s.step(0.02)
    assert same_pose(tgt, POSE_A)
    tgt.left[0, 3] = 7.0  # caller mutates a returned target
    s.on_feedback(0.04, POSE_A)
    assert same_pose(s.step(0.04)[1], POSE_A)


def test_non_finite_feedback_neither_seeds_nor_refreshes():
    bad = TargetPair(POSE_A.left.copy(), POSE_A.right.copy(), float("nan"), 0.0)
    bad.left[0, 3] = np.inf
    s = ChunkScheduler(); s.on_feedback(0.0, bad)
    assert s.step(0.0) == (AdapterState.IDLE_UNSEEDED, None)
    s.on_feedback(0.0, POSE_A)
    s.on_feedback(0.4, bad)
    assert s.step(0.6) == (AdapterState.SAFE_STOP, None)


# ---- fix round 2 ----

def _offset_continuation(old, k0, t0):
    """Chunk stamped at t0 that continues `old` from step k0, shifted 3 cm in x and 0.2 rad in yaw."""
    rz = Rotation.from_euler("z", 0.2).as_matrix()

    def moved(t):
        T = arm_target_to_se3(t)
        T[:3, :3] = rz @ T[:3, :3]  # yaw in place
        T[0, 3] += 0.03
        return se3_to_arm_target(T, t.grip_closed)

    return CanonicalBimanualChunk(
        t0, old.step_dt_s, old.frame_convention,
        [moved(t) for t in old.left[k0:]], [moved(t) for t in old.right[k0:]],
    )


def test_offset_chunk_switch_in_tracking_is_blended_for_both_arms():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    old = _moving_chunk()
    assert s.push_chunk(old, now=0.0)
    outs = []
    _run(s, 0.0, 0.40, outs)
    assert outs[-1][1] is AdapterState.TRACKING
    new = _offset_continuation(old, 12, 0.40)
    assert s.push_chunk(new, now=0.40)
    _run(s, 0.40, 0.90, outs)
    # after the blend the output follows the NEW chunk
    assert same_pose(next(o[2] for o in outs if abs(o[0] - 0.60) < 1e-9), pose_at(new, 6), atol=1e-6)
    tail = [o for o in outs if o[0] >= 0.30]
    for arm in ("left", "right"):
        pos = [np.linalg.norm(getattr(b[2], arm)[:3, 3] - getattr(a[2], arm)[:3, 3]) for a, b in zip(tail, tail[1:])]
        rot = [
            Rotation.from_matrix(getattr(a[2], arm)[:3, :3].T @ getattr(b[2], arm)[:3, :3]).magnitude()
            for a, b in zip(tail, tail[1:])
        ]
        assert max(pos) < 0.012 and max(rot) < 0.05


def _bad(**kw):
    p = TargetPair(POSE_A.left.copy(), POSE_A.right.copy(), 0.0, 0.0)
    if "left" in kw: p.left[0, 3] = kw["left"]
    if "right" in kw: p.right[1, 3] = kw["right"]
    return TargetPair(p.left, p.right, kw.get("lg", 0.0), kw.get("rg", 0.0))


@pytest.mark.parametrize(
    "bad", [_bad(left=np.inf), _bad(right=np.nan), _bad(lg=np.nan), _bad(rg=np.inf)],
    ids=["left_pose", "right_pose", "left_grip", "right_grip"],
)
def test_each_non_finite_feedback_field_is_ignored(bad):
    s = ChunkScheduler(); s.on_feedback(0.0, bad)
    assert s.step(0.0) == (AdapterState.IDLE_UNSEEDED, None)
    s.on_feedback(0.0, POSE_A)
    s.on_feedback(0.4, bad)
    assert s.step(0.6) == (AdapterState.SAFE_STOP, None)


def test_reject_just_past_last_step_without_slack():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(0.0, steps=30, dt=1 / 30), now=(29 + 5e-10) / 30) is False


def test_future_stamp_boundary_both_sides():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(0.099), now=0.0) is True
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(0.101), now=0.0) is False


# ---- fix round 3 ----

def _hold_at_setup(kind):
    s = ChunkScheduler(blend_s=0.0 if kind == "tracking" else 0.15); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(_moving_chunk(), now=0.0)
    out = []
    _run(s, 0.0, 0.4 if kind == "tracking" else 0.04, out)
    assert out[-1][1] is (AdapterState.TRACKING if kind == "tracking" else AdapterState.RAMP_TO_TRACK)
    return s, out[-1][2], out[-1][0] + 0.02


@pytest.mark.parametrize("kind", ["tracking", "ramp"])
def test_hold_at_outputs_given_pose_and_copies_it(kind):
    s, _, t = _hold_at_setup(kind)
    at = TargetPair(POSE_B.left.copy(), POSE_B.right.copy(), 0.3, 0.6)
    s.request_hold(at=at)
    at.left[0, 3] = 9.0  # caller mutates afterwards
    for k in range(3):
        s.on_feedback(t, POSE_A); state, tgt = s.step(t); t += 0.02
        assert state is AdapterState.HOLD
        assert same_pose(tgt, TargetPair(POSE_B.left, POSE_B.right, 0.3, 0.6))


def test_hold_at_ignored_in_idle_and_safe_stop():
    s = ChunkScheduler(); s.request_hold(at=POSE_B)
    assert s.step(0.0) == (AdapterState.IDLE_UNSEEDED, None)
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A); s.request_stop(); s.request_hold(at=POSE_B)
    assert s.step(0.02) == (AdapterState.SAFE_STOP, None)


def test_non_finite_hold_at_falls_back_to_last_emitted():
    s, last, t = _hold_at_setup("tracking")
    bad = TargetPair(POSE_B.left.copy(), POSE_B.right.copy(), float("nan"), 0.0)
    s.request_hold(at=bad)
    s.on_feedback(t, POSE_A); state, tgt = s.step(t)
    assert state is AdapterState.HOLD and same_pose(tgt, last)


# ---- fix round 4 ----

def _exhausted_hold():
    s = ChunkScheduler(blend_s=0.0); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(0.0, steps=5, dt=1 / 30), now=0.0)
    out = []
    _run(s, 0.0, 0.3, out)
    assert out[-1][1] is AdapterState.HOLD
    return s, out[-1][2], out[-1][0] + 0.02


def test_hold_at_acts_in_hold_after_chunk_exhausted():
    s, last, t = _exhausted_hold()
    assert same_pose(last, POSE_B)  # held at the chunk end, not at `at`
    at = TargetPair(_T([0.4, 0.1, 0.15], 0.3), _T([0.4, -0.1, 0.15], -0.3), 0.2, 0.4)
    s.request_hold(at=at)
    for _ in range(3):
        s.on_feedback(t, POSE_A); state, tgt = s.step(t); t += 0.02
        assert state is AdapterState.HOLD and same_pose(tgt, at)


def test_request_hold_without_at_in_hold_changes_nothing():
    s, last, t = _exhausted_hold()
    s.request_hold()
    s.on_feedback(t, POSE_A); state, tgt = s.step(t)
    assert state is AdapterState.HOLD and same_pose(tgt, last)


@pytest.mark.parametrize("kind", ["tracking", "hold"])
def test_push_after_hold_at_blends_from_at(kind):
    at = TargetPair(_T([0.4, 0.1, 0.15], 0.3), _T([0.4, -0.1, 0.15], -0.3), 0.2, 0.4)
    if kind == "tracking":
        s, _, t = _hold_at_setup("tracking")
    else:
        s, _, t = _exhausted_hold()
    s.blend_s = 0.15  # setups use blend_s=0; the blend source is only observable with a blend
    s.request_hold(at=at)
    s.on_feedback(t, POSE_A)
    assert s.push_chunk(straight_chunk(t), now=t)
    state, tgt = s.step(t)  # blend weight 0: still `at`
    assert state is AdapterState.RAMP_TO_TRACK and same_pose(tgt, at)
