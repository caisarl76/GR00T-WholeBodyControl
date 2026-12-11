"""R2SI primitive commands -> 50 Hz pelvis-frame CanonicalBimanualChunk (trapezoid profile)."""

import math
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from gear_sonic.utils.vla_adapter.canonical_types import (
    CanonicalArmTarget,
    CanonicalBimanualChunk,
    se3_to_arm_target,
)
from gear_sonic.utils.vla_adapter.chunk_scheduler import TargetPair

DT = 0.02
MAX_LIN = 0.15  # m/s
MAX_ANG = 0.8  # rad/s
T_ACC = 0.2  # s, ramp up and ramp down


def _s_curve(t: float, T: float) -> float:
    """Normalised distance (0..1) of a trapezoid velocity profile with ramps T_ACC, total T."""
    v = 1.0 / (T - T_ACC)
    if t <= T_ACC:
        return 0.5 * v * t * t / T_ACC
    if t < T - T_ACC:
        return 0.5 * v * T_ACC + v * (t - T_ACC)
    return 1.0 - 0.5 * v * (T - t) ** 2 / T_ACC


def _chunk(now: float, left: list, right: list) -> CanonicalBimanualChunk:
    return CanonicalBimanualChunk(now, DT, "g1_pelvis", left, right)


def _hold(T: np.ndarray, g: float) -> CanonicalArmTarget:
    return se3_to_arm_target(T, g)


def _cur(current: TargetPair, side: str) -> tuple[np.ndarray, float]:
    """(pose, grip) of one arm; rejects an unknown side."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    return (current.left, current.left_grip) if side == "left" else (current.right, current.right_grip)


def _pack(current: TargetPair, side: str, moving: list, now: float) -> CanonicalBimanualChunk:
    """The other arm holds its current pose for as many steps as the moving arm."""
    other = "right" if side == "left" else "left"
    still = [_hold(*_cur(current, other))] * len(moving)
    return _chunk(now, moving, still) if side == "left" else _chunk(now, still, moving)


def move_tcp(
    current: TargetPair, side: Literal["left", "right"], T_target_tcp: np.ndarray, now: float
) -> CanonicalBimanualChunk:
    T0, g = _cur(current, side)
    T1 = np.asarray(T_target_tcp, dtype=float)
    dist = np.linalg.norm(T1[:3, 3] - T0[:3, 3])
    ang = Rotation.from_matrix(T0[:3, :3].T @ T1[:3, :3]).magnitude()
    # Peak speed = distance / (T - T_ACC), so this T makes the slower limit exactly binding.
    T = max(max(dist / MAX_LIN, ang / MAX_ANG) + T_ACC, 2 * T_ACC)
    n = math.ceil(T / DT - 1e-9)  # stretch T to a whole number of steps: only lowers speed
    T = n * DT
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([T0[:3, :3], T1[:3, :3]])))
    moving = []
    for k in range(n + 1):
        s = _s_curve(k * DT, T)
        Tk = np.eye(4)
        Tk[:3, 3] = (1 - s) * T0[:3, 3] + s * T1[:3, 3]
        Tk[:3, :3] = slerp([s]).as_matrix()[0]
        moving.append(_hold(Tk, g))
    return _pack(current, side, moving, now)


def shift_ee(current: TargetPair, side, dxyz_pelvis: np.ndarray, now: float):
    T = _cur(current, side)[0].copy()
    T[:3, 3] += np.asarray(dxyz_pelvis, dtype=float)
    return move_tcp(current, side, T, now)


def rotate_ee(current: TargetPair, side, rotvec_pelvis: np.ndarray, now: float):
    if not np.linalg.norm(rotvec_pelvis) <= np.pi:  # also rejects NaN
        raise ValueError("|rotvec| must be <= pi (the profile takes the short way round)")
    T = _cur(current, side)[0].copy()
    T[:3, :3] = Rotation.from_rotvec(rotvec_pelvis).as_matrix() @ T[:3, :3]
    return move_tcp(current, side, T, now)


def move_ee(
    current: TargetPair,
    side,
    T_target_wrist: np.ndarray,
    wrist_T_pinch_tcp: np.ndarray,
    now: float,
):
    return move_tcp(current, side, np.asarray(T_target_wrist) @ np.asarray(wrist_T_pinch_tcp), now)


def grip(current: TargetPair, side, closed: float, now: float, duration_s: float = 0.5):
    if not 0.0 <= closed <= 1.0:
        raise ValueError(f"closed must be in [0, 1], got {closed}")
    if not duration_s > 0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}")
    T, g0 = _cur(current, side)
    n = max(1, round(duration_s / DT))
    # Clip: float error can leave a ramp value one ulp outside [0, 1]; the end is exact.
    ramp = [min(max(g0 + (closed - g0) * k / n, 0.0), 1.0) for k in range(n)] + [closed]
    moving = [_hold(T, g) for g in ramp]
    return _pack(current, side, moving, now)


def wait(current: TargetPair, seconds: float, now: float):
    if not seconds > 0:
        raise ValueError(f"seconds must be > 0, got {seconds}")
    n = max(1, round(seconds / DT))
    return _chunk(
        now,
        [_hold(current.left, current.left_grip)] * n,
        [_hold(current.right, current.right_grip)] * n,
    )
