"""Map source-robot gripper TCP poses (per-arm source base frame) to G1 wrist poses (pelvis frame)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import yaml

_SIDES = ("left", "right")


@dataclass(frozen=True)
class WorkspaceConfig:
    pose_mode: Literal["absolute", "delta_chunk_start"]
    T_pelvis_srcbase: dict  # side -> (4, 4)
    scale: np.ndarray  # (3,)
    p_center_src: dict  # side -> (3,)
    R_src_to_g1: dict  # side -> (3, 3)
    wrist_T_pinch_tcp: dict  # side -> (4, 4)
    calibrated: bool = False

    def __post_init__(self):
        if self.pose_mode not in ("absolute", "delta_chunk_start"):
            raise ValueError(f"unknown pose_mode {self.pose_mode!r}")
        if np.shape(self.scale) != (3,) or not np.all(np.asarray(self.scale) > 0):
            raise ValueError(f"scale must be 3 positive values, got {self.scale}")
        if self.pose_mode == "absolute" and not np.allclose(self.scale, 1.0):
            raise ValueError(f"pose_mode='absolute' requires scale [1, 1, 1], got {self.scale}")


def load_workspace_config(path: str | Path) -> WorkspaceConfig:
    with open(path) as f:
        raw = yaml.safe_load(f)

    def per_side(key):
        return {s: np.asarray(raw[key][s], dtype=float) for s in _SIDES}

    if not isinstance(raw["calibrated"], bool):  # bool("false") is True
        raise ValueError(f"calibrated must be true or false (a YAML bool), got {raw['calibrated']!r}")

    return WorkspaceConfig(
        pose_mode=raw["pose_mode"],
        T_pelvis_srcbase=per_side("T_pelvis_srcbase"),
        scale=np.asarray(raw["scale"], dtype=float),
        p_center_src=per_side("p_center_src"),
        R_src_to_g1=per_side("R_src_to_g1"),
        wrist_T_pinch_tcp=per_side("wrist_T_pinch_tcp"),
        calibrated=raw["calibrated"],
    )


def anchor_from_camera(T_pelvis_cam: np.ndarray, T_srcbase_cam: np.ndarray) -> np.ndarray:
    """T_pelvis_srcbase from the shared camera pose. Call once per arm base."""
    return T_pelvis_cam @ np.linalg.inv(T_srcbase_cam)


def source_tcp_to_g1_wrist(cfg: WorkspaceConfig, side: str, T_srcbase_tcp: np.ndarray) -> np.ndarray:
    R_base = cfg.T_pelvis_srcbase[side][:3, :3]
    t_base = cfg.T_pelvis_srcbase[side][:3, 3]
    p_c = cfg.p_center_src[side]
    T = np.eye(4)
    T[:3, :3] = R_base @ T_srcbase_tcp[:3, :3] @ cfg.R_src_to_g1[side]
    # Design doc 5.3: scale acts in the pelvis frame, after R_base.
    T[:3, 3] = cfg.scale * (R_base @ (T_srcbase_tcp[:3, 3] - p_c)) + R_base @ p_c + t_base
    return T @ np.linalg.inv(cfg.wrist_T_pinch_tcp[side])


def g1_wrist_to_source_tcp(cfg: WorkspaceConfig, side: str, T_pelvis_wrist: np.ndarray) -> np.ndarray:
    R_base = cfg.T_pelvis_srcbase[side][:3, :3]
    t_base = cfg.T_pelvis_srcbase[side][:3, 3]
    p_c = cfg.p_center_src[side]
    T_tcp = T_pelvis_wrist @ cfg.wrist_T_pinch_tcp[side]
    T = np.eye(4)
    T[:3, :3] = R_base.T @ T_tcp[:3, :3] @ cfg.R_src_to_g1[side].T
    T[:3, 3] = p_c + R_base.T @ ((T_tcp[:3, 3] - t_base - R_base @ p_c) / cfg.scale)
    return T
