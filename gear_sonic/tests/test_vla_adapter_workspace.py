import dataclasses
from pathlib import Path

import numpy as np
import pytest

from gear_sonic.utils.vla_adapter.workspace_mapper import (
    anchor_from_camera,
    g1_wrist_to_source_tcp,
    load_workspace_config,
    source_tcp_to_g1_wrist,
)

CFG_PATH = Path(__file__).resolve().parents[1] / "config" / "vla_adapter" / "agilex_xvla.yaml"


def random_se3(seed):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    T = np.eye(4)
    T[:3, :3] = Q
    T[:3, 3] = rng.uniform(-0.5, 0.5, 3)
    return T


def test_forward_inverse_roundtrip():
    cfg = load_workspace_config(CFG_PATH)
    T = random_se3(seed=0)
    for side in ("left", "right"):
        back = g1_wrist_to_source_tcp(cfg, side, source_tcp_to_g1_wrist(cfg, side, T))
        np.testing.assert_allclose(back, T, atol=1e-9)


def test_roundtrip_with_nonunit_scale_in_delta_mode():
    cfg = dataclasses.replace(
        load_workspace_config(CFG_PATH),
        pose_mode="delta_chunk_start",
        scale=np.array([0.8, 0.67, 1.2]),
        T_pelvis_srcbase={"left": random_se3(10), "right": random_se3(11)},
        p_center_src={"left": np.array([0.2, 0.1, 0.3]), "right": np.array([0.2, -0.1, 0.3])},
    )
    T = random_se3(seed=3)
    for side in ("left", "right"):
        T_w = source_tcp_to_g1_wrist(cfg, side, T)
        back = g1_wrist_to_source_tcp(cfg, side, T_w)
        np.testing.assert_allclose(back, T, atol=1e-9)
        # Design doc 5.3-1: p = p_anchor + S * R_base (p_src - p_center), scale after R_base.
        Tb, pc = cfg.T_pelvis_srcbase[side], cfg.p_center_src[side]
        expected = Tb[:3, :3] @ pc + Tb[:3, 3] + cfg.scale * (Tb[:3, :3] @ (T[:3, 3] - pc))
        T_tcp = T_w @ cfg.wrist_T_pinch_tcp[side]
        np.testing.assert_allclose(T_tcp[:3, 3], expected, atol=1e-9)


def test_rotation_composition_and_approach_axis_with_nonidentity_base():
    cfg = dataclasses.replace(
        load_workspace_config(CFG_PATH),
        T_pelvis_srcbase={"left": random_se3(20), "right": random_se3(21)},
    )
    T = random_se3(seed=4)
    for side in ("left", "right"):
        T_w = source_tcp_to_g1_wrist(cfg, side, T)
        Tb = cfg.T_pelvis_srcbase[side]
        # G1 wrist +X is the source gripper approach axis (Piper +Z).
        np.testing.assert_allclose(T_w[:3, 0], Tb[:3, :3] @ T[:3, :3] @ [0, 0, 1], atol=1e-9)
        # Full rotation is R_base @ R_tcp @ R_src_to_g1; use that R (not the output) to place the wrist behind the pinch point.
        R = Tb[:3, :3] @ T[:3, :3] @ cfg.R_src_to_g1[side]
        np.testing.assert_allclose(T_w[:3, :3], R, atol=1e-9)
        offset = cfg.wrist_T_pinch_tcp[side][:3, 3]
        np.testing.assert_allclose(T_w[:3, 3], (Tb @ T)[:3, 3] - R @ offset, atol=1e-9)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pose_mode": "Absolute", "scale": np.array([1.0, 0.67, 1.0])},
        {"pose_mode": "bogus"},
        {"pose_mode": "delta_chunk_start", "scale": np.array([1.0, 1.0])},
        {"pose_mode": "delta_chunk_start", "scale": np.array([1.0, 0.0, 1.0])},
        {"pose_mode": "delta_chunk_start", "scale": np.array([1.0, -1.0, 1.0])},
    ],
)
def test_config_guard_rejects_bad_mode_or_scale(kwargs):
    with pytest.raises(ValueError):
        dataclasses.replace(load_workspace_config(CFG_PATH), **kwargs)


def test_absolute_mode_rejects_scale():
    with pytest.raises(ValueError):
        dataclasses.replace(load_workspace_config(CFG_PATH), scale=np.array([1.0, 0.67, 1.0]))


def test_config_loads_starting_values():
    cfg = load_workspace_config(CFG_PATH)
    assert cfg.calibrated is False
    assert cfg.pose_mode == "absolute"
    np.testing.assert_allclose(cfg.T_pelvis_srcbase["left"][:3, 3], [0.0, 0.30, -0.10])
    np.testing.assert_allclose(cfg.T_pelvis_srcbase["right"][:3, 3], [0.0, -0.30, -0.10])
    # wrist +X (approach axis) column equals source +Z
    np.testing.assert_allclose(cfg.R_src_to_g1["left"] @ [1, 0, 0], [0, 0, 1], atol=1e-12)


def test_anchor_from_camera_keeps_hand_eye_consistency():
    T_srcbase_cam, T_pelvis_cam = random_se3(1), random_se3(2)
    T_pelvis_srcbase = anchor_from_camera(T_pelvis_cam, T_srcbase_cam)
    p_src = np.array([0.4, -0.1, 0.2, 1.0])
    p_cam_src = np.linalg.inv(T_srcbase_cam) @ p_src
    p_cam_g1 = np.linalg.inv(T_pelvis_cam) @ (T_pelvis_srcbase @ p_src)
    np.testing.assert_allclose(p_cam_g1, p_cam_src, atol=1e-9)


def test_each_arm_uses_its_own_source_base():
    cfg = load_workspace_config(CFG_PATH)
    T = np.eye(4)
    T[:3, 3] = [0.25, 0.0, 0.27]
    # Compare pinch points: the measured offset has a +-y part that would otherwise leak into the wrist spacing.
    tcp = {s: (source_tcp_to_g1_wrist(cfg, s, T) @ cfg.wrist_T_pinch_tcp[s])[:3, 3] for s in ("left", "right")}
    d = tcp["left"] - tcp["right"]
    np.testing.assert_allclose(d[1], 0.60, atol=0.02)
    for side in ("left", "right"):
        np.testing.assert_allclose(
            g1_wrist_to_source_tcp(cfg, side, source_tcp_to_g1_wrist(cfg, side, T)), T, atol=1e-9
        )


def test_scale_one_matches_plain_base_transform():
    cfg = load_workspace_config(CFG_PATH)
    T = random_se3(5)
    for side in ("left", "right"):
        T_w = source_tcp_to_g1_wrist(cfg, side, T)
        T_tcp = T_w @ cfg.wrist_T_pinch_tcp[side]
        np.testing.assert_allclose(T_tcp[:3, 3], (cfg.T_pelvis_srcbase[side] @ T)[:3, 3], atol=1e-9)


def test_tcp_offset_is_applied_in_wrist_frame():
    cfg = load_workspace_config(CFG_PATH)
    T_w = source_tcp_to_g1_wrist(cfg, "left", np.eye(4))
    T_tcp = T_w @ cfg.wrist_T_pinch_tcp["left"]
    offset = cfg.wrist_T_pinch_tcp["left"][:3, 3]
    assert np.linalg.norm(T_tcp[:3, 3] - T_w[:3, 3]) == pytest.approx(np.linalg.norm(offset), abs=1e-9)
    assert 0.08 < offset[0] < 0.25  # pinch point is in front of the wrist


@pytest.mark.parametrize("value", ['"false"', '"true"', "0", "1", "no_", "null"])
def test_calibrated_must_be_a_real_bool(tmp_path, value):
    # bool("false") is True: a quoted value must not turn an uncalibrated config into a calibrated one.
    text = CFG_PATH.read_text()
    assert text.count("calibrated: false") == 1
    bad = tmp_path / "cfg.yaml"
    bad.write_text(text.replace("calibrated: false", f"calibrated: {value}"))
    with pytest.raises(ValueError, match="calibrated"):
        load_workspace_config(bad)
    bad.write_text(text.replace("calibrated: false", "calibrated: true"))
    assert load_workspace_config(bad).calibrated is True
