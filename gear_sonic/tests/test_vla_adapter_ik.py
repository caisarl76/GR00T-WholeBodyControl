import time

import numpy as np
import pytest

from gear_sonic.utils.vla_adapter.pink_17d_ik import (
    UPPER17_JOINT_NAMES,
    Pink17DIK,
    upper17_from_body29,
)

STANDING = np.array([0, 0, 0, 0.2, 0.2, 0.2, -0.2, 0, 0, 0.6, 0.6, 0, 0, 0, 0, 0, 0], dtype=np.float64)


def test_upper17_order_is_interleaved():
    body = np.arange(29, dtype=float)
    np.testing.assert_array_equal(
        upper17_from_body29(body),
        [12, 13, 14, 15, 22, 16, 23, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28],
    )
    assert UPPER17_JOINT_NAMES[3] == "left_shoulder_pitch_joint"
    assert UPPER17_JOINT_NAMES[4] == "right_shoulder_pitch_joint"


def test_left_joint_moves_only_left_wrist():
    ik = Pink17DIK()
    l0, r0 = ik.fk_wrists(STANDING)
    q = STANDING.copy()
    q[3] += 0.3  # left_shoulder_pitch
    l1, r1 = ik.fk_wrists(q)
    assert np.linalg.norm(l1[:3, 3] - l0[:3, 3]) > 0.02
    np.testing.assert_allclose(r1, r0, atol=1e-9)


def test_fk_frame_matches_fk_wrists_and_leaves_solver_state():
    ik = Pink17DIK()
    ik.seed(STANDING)
    l, _ = ik.fk_wrists(STANDING)
    q_before = ik.ik.configuration.q.copy()
    other = STANDING.copy()
    other[3] += 0.3
    np.testing.assert_allclose(ik.fk_frame(STANDING, "left_wrist_yaw_link"), l, atol=1e-12)
    ik.fk_frame(other, "left_wrist_yaw_link")
    np.testing.assert_array_equal(ik.ik.configuration.q, q_before)


def test_solve_before_seed_raises():
    with pytest.raises(RuntimeError):
        Pink17DIK().solve(np.eye(4), np.eye(4))


def test_seeded_solve_at_current_pose_does_not_jump():
    ik = Pink17DIK()
    ik.seed(STANDING)
    q = ik.solve(*ik.fk_wrists(STANDING))
    assert np.max(np.abs(q - STANDING)) < 0.01


def test_reachable_target_converges():
    ik = Pink17DIK()
    ik.seed(STANDING)
    l, r = ik.fk_wrists(STANDING)
    l = l.copy()
    l[:3, 3] += [0.05, 0.03, 0.05]
    for _ in range(100):  # 2 s
        q = ik.solve(l, r)
    got, _ = ik.fk_wrists(q)
    assert np.linalg.norm(got[:3, 3] - l[:3, 3]) < 0.01


def test_waist_pitch_limit_holds_for_far_target():
    ik = Pink17DIK()
    ik.seed(STANDING)
    l, r = ik.fk_wrists(STANDING)
    l = l.copy()
    r = r.copy()
    l[0, 3] += 1.0
    r[0, 3] += 1.0
    for _ in range(200):
        q = ik.solve(l, r)
    assert -0.25 - 1e-6 <= q[2] <= 0.45 + 1e-6  # waist_pitch
    assert np.all(np.isfinite(q))


def test_solve_time_budget():
    ik = Pink17DIK()
    ik.seed(STANDING)
    targets = ik.fk_wrists(STANDING)
    t = []
    for _ in range(200):
        t0 = time.perf_counter()
        ik.solve(*targets)
        t.append(time.perf_counter() - t0)
    assert np.percentile(t, 99) < 0.005


@pytest.mark.parametrize("pitch", [0.5, -0.3])
def test_seed_outside_limits_is_clipped(pitch):
    ik = Pink17DIK()
    q0 = STANDING.copy()
    q0[2] = pitch
    ik.seed(q0)
    q = ik.solve(*ik.fk_wrists(STANDING))
    assert -0.25 - 1e-6 <= q[2] <= 0.45 + 1e-6
    assert -0.25 - 1e-6 <= ik.ik.configuration.q[ik._idx[2]] <= 0.45 + 1e-6


def test_non_finite_input_raises_and_keeps_state():
    ik = Pink17DIK()
    bad = STANDING.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError):
        ik.seed(bad)
    ik.seed(STANDING)
    q_before = ik.ik.configuration.q.copy()
    l, r = ik.fk_wrists(STANDING)
    l = l.copy()
    l[0, 3] = np.inf
    with pytest.raises(ValueError):
        ik.solve(l, r)
    np.testing.assert_array_equal(ik.ik.configuration.q, q_before)
    assert np.all(np.isfinite(ik.solve(*ik.fk_wrists(STANDING))))


# First 17D pose sent in live sim run 1 (near-straight arms, the singular start of the bad 5 cm move).
RUN1_SEED = np.array(
    [0.00018134, 0.00501267, 0.00519857, -0.02348278, 0.00650616, 0.25724494, -0.24118923, -0.58676141, 0.62310094,
     1.07268512, 1.20677114, -0.08579117, -0.31677938, 0.00238882, 0.20752383, 0.03913396, -0.09673905]
)  # fmt: skip


def shift_right_wrist_up(ik, seed=RUN1_SEED, steps=150):
    """Seed, move the right wrist target +5 cm in z (pelvis frame), solve `steps` ticks; return (q, residual m)."""
    ik.seed(seed)
    l, r = ik.fk_wrists(seed)
    r = r.copy()
    r[2, 3] += 0.05
    for _ in range(steps):
        q = ik.solve(l, r)
    return q, np.linalg.norm(ik.fk_wrists(q)[1][:3, 3] - r[:3, 3])


def test_small_wrist_shift_does_not_spin_redundant_joints():
    q, resid = shift_right_wrist_up(Pink17DIK())
    d = np.abs(q - RUN1_SEED)
    assert resid < 0.005
    assert d[UPPER17_JOINT_NAMES.index("right_wrist_roll_joint")] < 0.3
    assert d[UPPER17_JOINT_NAMES.index("right_shoulder_yaw_joint")] < 0.4


def test_wrist_shift_sequence_keeps_waist_pitch_off_its_limit():
    # The 12 shift_ee lines of primitives_tracking.jsonl (x, y, z; +-5 cm; each wrist), 1 s each. Live sim run 2:
    # uniform posture weights sent waist_pitch to -0.25 on the +z shift, but the controller barely follows waist pitch.
    ik = Pink17DIK()
    ik.seed(RUN1_SEED)
    lo, hi = ik.model.lowerPositionLimit[ik._idx[2]], ik.model.upperPositionLimit[ik._idx[2]]
    l, r = (T.copy() for T in ik.fk_wrists(RUN1_SEED))
    for axis in range(3):
        for target, d in ((l, 0.05), (r, 0.05), (l, -0.05), (r, -0.05)):
            target[axis, 3] += d
            for _ in range(50):
                q = ik.solve(l, r)
                assert lo + 0.02 < q[2] < hi - 0.02  # waist_pitch
            gl, gr = ik.fk_wrists(q)
            assert np.linalg.norm(gl[:3, 3] - l[:3, 3]) < 0.005
            assert np.linalg.norm(gr[:3, 3] - r[:3, 3]) < 0.005
