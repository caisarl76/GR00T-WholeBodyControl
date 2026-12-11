"""Measured G1 state -> virtual source-robot state (EE space) and camera extrinsics, all via FK."""

import numpy as np

from gear_sonic.utils.vla_adapter.chunk_scheduler import TargetPair
from gear_sonic.utils.vla_adapter.decoders.xvla_ee6d import matrix_to_xvla_rot6d
from gear_sonic.utils.vla_adapter.dex3_pinch_mapper import hand_joints_to_grip
from gear_sonic.utils.vla_adapter.pink_17d_ik import Pink17DIK, upper17_from_body29
from gear_sonic.utils.vla_adapter.workspace_mapper import WorkspaceConfig, g1_wrist_to_source_tcp


def _body(body_q) -> np.ndarray:
    """Validated upper-17 joints from a (29,) finite body vector; ValueError otherwise."""
    try:
        q = np.asarray(body_q, dtype=float)
    except (TypeError, ValueError) as e:
        raise ValueError(f"body_q is not numeric: {e}") from e
    if q.shape != (29,) or not np.all(np.isfinite(q)):
        raise ValueError(f"body_q must be finite with shape (29,), got shape {q.shape}")
    return upper17_from_body29(q)


def _grip(side: str, q) -> float:
    try:
        a = np.asarray(q, dtype=float)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{side} hand feedback is not numeric: {e}") from e
    if a.shape != (7,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{side} hand feedback must be finite with shape (7,), got shape {a.shape}")
    return hand_joints_to_grip(side, a)


def g1_state_to_target_pair(
    ik: Pink17DIK, cfg: WorkspaceConfig, body_q: np.ndarray, left_hand_q: np.ndarray, right_hand_q: np.ndarray
) -> TargetPair:
    """Current pinch-TCP poses (pelvis frame) and grips, for ChunkScheduler.on_feedback."""
    gl, gr = _grip("left", left_hand_q), _grip("right", right_hand_q)
    wl, wr = ik.fk_wrists(_body(body_q))
    return TargetPair(
        left=wl @ cfg.wrist_T_pinch_tcp["left"],
        right=wr @ cfg.wrist_T_pinch_tcp["right"],
        left_grip=gl,
        right_grip=gr,
    )


def g1_state_to_source_ee20(
    ik: Pink17DIK, cfg: WorkspaceConfig, body_q: np.ndarray, left_hand_q: np.ndarray, right_hand_q: np.ndarray
) -> np.ndarray:
    """X-VLA 20D state: per arm [xyz, rot6d (row-major), grip_closed], in that arm's source base frame."""
    gl, gr = _grip("left", left_hand_q), _grip("right", right_hand_q)
    wl, wr = ik.fk_wrists(_body(body_q))
    out = []
    for side, wrist, grip in (("left", wl, gl), ("right", wr, gr)):
        T = g1_wrist_to_source_tcp(cfg, side, wrist)
        out.append(np.concatenate([T[:3, 3], matrix_to_xvla_rot6d(T[:3, :3]), [grip]]))
    return np.concatenate(out)


def camera_extrinsics(
    ik: Pink17DIK, body_q: np.ndarray, mounts: dict[str, tuple[str, np.ndarray]]
) -> dict[str, np.ndarray]:
    """T_pelvis_cam per camera from FK of its parent link; base orientation is not needed (pelvis frame)."""
    q = _body(body_q)
    return {name: ik.fk_frame(q, link) @ np.asarray(T_link_cam) for name, (link, T_link_cam) in mounts.items()}
