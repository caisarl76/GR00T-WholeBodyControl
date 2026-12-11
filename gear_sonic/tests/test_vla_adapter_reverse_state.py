from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gear_sonic.utils.teleop.xr_upperbody_bridge import G1_UPPER_BODY_JOINT_INDICES
from gear_sonic.utils.vla_adapter.canonical_types import rot6d_to_matrix
from gear_sonic.utils.vla_adapter.dex3_pinch_mapper import grip_to_hand_joints
from gear_sonic.utils.vla_adapter.gates import pose_error
from gear_sonic.utils.vla_adapter.pink_17d_ik import Pink17DIK
from gear_sonic.utils.vla_adapter.reverse_state_mapper import (
    camera_extrinsics,
    g1_state_to_source_ee20,
    g1_state_to_target_pair,
)
from gear_sonic.utils.vla_adapter.workspace_mapper import load_workspace_config, source_tcp_to_g1_wrist

CFG_PATH = Path(__file__).resolve().parents[1] / "config" / "vla_adapter" / "agilex_xvla.yaml"
STANDING = np.array([0, 0, 0, 0.2, 0.2, 0.2, -0.2, 0, 0, 0.6, 0.6, 0, 0, 0, 0, 0, 0], dtype=np.float64)


def _standing_body():
    body = np.zeros(29)
    body[G1_UPPER_BODY_JOINT_INDICES] = STANDING
    return body


def test_forward_then_reverse_recovers_source_pose():
    ik, cfg = Pink17DIK(), load_workspace_config(CFG_PATH)
    ee20 = g1_state_to_source_ee20(
        ik, cfg, _standing_body(), grip_to_hand_joints("left", 0.5), grip_to_hand_joints("right", 0.0)
    )
    assert ee20.shape == (20,) and ee20[9] == pytest.approx(0.5, abs=1e-5) and ee20[19] == pytest.approx(0.0)
    fk = ik.fk_wrists(STANDING)
    for side, i, off in (("left", 0, 0), ("right", 1, 10)):
        T = np.eye(4)
        T[:3, 3] = ee20[off : off + 3]
        T[:3, :3] = rot6d_to_matrix(ee20[off + 3 : off + 9].reshape(3, 2).T.reshape(6))  # row-major -> column-major
        np.testing.assert_allclose(source_tcp_to_g1_wrist(cfg, side, T), fk[i], atol=1e-6)


def test_target_pair_is_pelvis_frame_pinch_tcp():
    ik, cfg = Pink17DIK(), load_workspace_config(CFG_PATH)
    pair = g1_state_to_target_pair(
        ik, cfg, _standing_body(), grip_to_hand_joints("left", 1.0), grip_to_hand_joints("right", 0.0)
    )
    l, r = ik.fk_wrists(STANDING)
    np.testing.assert_allclose(pair.left, l @ cfg.wrist_T_pinch_tcp["left"], atol=1e-9)
    np.testing.assert_allclose(pair.right, r @ cfg.wrist_T_pinch_tcp["right"], atol=1e-9)
    assert pair.left_grip == pytest.approx(1.0, abs=1e-5) and pair.right_grip == pytest.approx(0.0)


def test_camera_extrinsics_follow_waist_yaw():
    ik = Pink17DIK()
    mounts = {"head": ("torso_link", np.eye(4))}
    b0 = np.zeros(29)
    b1 = b0.copy()
    b1[12] = 0.4  # waist_yaw
    T0 = camera_extrinsics(ik, b0, mounts)["head"]
    T1 = camera_extrinsics(ik, b1, mounts)["head"]
    assert pose_error(T0, T1)[1] == pytest.approx(0.4, abs=1e-6)
    c, s = np.cos(0.4), np.sin(0.4)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    np.testing.assert_allclose(T1[:3, :3] @ T0[:3, :3].T, Rz, atol=1e-6)


def test_camera_extrinsics_applies_link_offset():
    ik = Pink17DIK()
    off = np.eye(4)
    off[:3, :3] = Rotation.from_euler("xyz", [0.3, -0.5, 0.7]).as_matrix()
    off[:3, 3] = [0.1, 0.05, 0.2]
    b = np.zeros(29)
    b[12] = 0.4  # non-identity torso rotation so T @ off != off @ T
    q = b[G1_UPPER_BODY_JOINT_INDICES]
    T = camera_extrinsics(ik, b, {"c": ("torso_link", off)})["c"]
    np.testing.assert_allclose(T, ik.fk_frame(q, "torso_link") @ off, atol=1e-12)


@pytest.mark.parametrize("bad", [None, np.zeros(17), np.zeros((1, 29)), np.zeros(43), "nan"])
def test_bad_body_feedback_raises(bad):
    if isinstance(bad, str):
        bad = np.zeros(29)
        bad[3] = np.nan
    ik, cfg = Pink17DIK(), load_workspace_config(CFG_PATH)
    h = np.zeros(7)
    with pytest.raises(ValueError):
        g1_state_to_target_pair(ik, cfg, bad, h, h)
    with pytest.raises(ValueError):
        g1_state_to_source_ee20(ik, cfg, bad, h, h)
    with pytest.raises(ValueError):
        camera_extrinsics(ik, bad, {"head": ("torso_link", np.eye(4))})


def _hand(**kw):
    q = np.zeros(7)
    for i, v in kw.items():
        q[int(i[1:])] = v
    return q


@pytest.mark.parametrize(
    "bad",
    [None, np.zeros(6), np.zeros((1, 7)), _hand(i5=np.nan), _hand(i0=np.nan), _hand(i5=np.inf)],
)
def test_bad_hand_feedback_raises(bad):
    ik, cfg = Pink17DIK(), load_workspace_config(CFG_PATH)
    with pytest.raises(ValueError):
        g1_state_to_target_pair(ik, cfg, np.zeros(29), bad, np.zeros(7))
    with pytest.raises(ValueError):
        g1_state_to_source_ee20(ik, cfg, np.zeros(29), np.zeros(7), bad)
