"""Residual (reach) gate and two-hand distance gate. Pure numbers in, decision out."""

import math
from typing import Literal

import numpy as np


def pose_error(T_target: np.ndarray, T_actual: np.ndarray) -> tuple[float, float]:
    """Return (position error in m, rotation error in rad) between two 4x4 poses."""
    e_pos = float(np.linalg.norm(T_target[:3, 3] - T_actual[:3, 3]))
    R_rel = T_target[:3, :3].T @ T_actual[:3, :3]
    cos = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
    return e_pos, float(np.arccos(cos))


class ReachGate:
    """ok / warn / hold from the tracking residual; hold after N consecutive large errors."""

    def __init__(
        self,
        warn_pos_m: float = 0.04,
        warn_rot_rad: float = math.radians(20),
        hold_pos_m: float = 0.10,
        hold_frames: int = 10,
    ):
        self.warn_pos_m = warn_pos_m
        self.warn_rot_rad = warn_rot_rad
        self.hold_pos_m = hold_pos_m
        self.hold_frames = hold_frames
        self._streak = 0

    def update(self, e_pos_m: float, e_rot_rad: float) -> Literal["ok", "warn", "hold"]:
        if not (math.isfinite(e_pos_m) and math.isfinite(e_rot_rad)):
            return "hold"  # fail safe; leave the streak untouched
        self._streak = self._streak + 1 if e_pos_m > self.hold_pos_m else 0
        if self._streak >= self.hold_frames:
            return "hold"
        if e_pos_m > self.warn_pos_m or e_rot_rad > self.warn_rot_rad:
            return "warn"
        return "ok"

    def reset(self) -> None:
        self._streak = 0


def hands_too_close(
    p_left_palm: np.ndarray, p_right_palm: np.ndarray, min_dist_m: float = 0.08
) -> bool:
    d = np.linalg.norm(p_left_palm - p_right_palm)
    return bool(not np.isfinite(d) or d < min_dist_m)  # non-finite counts as too close
