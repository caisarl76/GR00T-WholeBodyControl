"""Canonical bimanual target types and rot6d helpers shared by the VLA adapter."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

_EPS = 1e-6


@dataclass(frozen=True)
class CanonicalArmTarget:
    pos_m: np.ndarray  # (3,)
    rot6d: np.ndarray  # (6,) first two matrix columns, column order
    grip_closed: float  # 0 open .. 1 closed


@dataclass(frozen=True)
class CanonicalBimanualChunk:
    created_monotonic_s: float
    step_dt_s: float
    frame_convention: Literal["source_base", "ee_delta_chunk_start", "g1_pelvis"]
    left: list[CanonicalArmTarget]
    right: list[CanonicalArmTarget]


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """Gram-Schmidt the two columns into a rotation matrix (3x3)."""
    r = np.asarray(rot6d, dtype=float)
    if r.shape != (6,) or not np.all(np.isfinite(r)):
        raise ValueError(f"rot6d must be finite with shape (6,), got {r.shape}")
    a, b = r[:3], r[3:]
    na = np.linalg.norm(a)
    if na < _EPS or np.linalg.norm(b) < _EPS:
        raise ValueError("rot6d column has near-zero length")
    c1 = a / na
    b = b - np.dot(c1, b) * c1
    nb = np.linalg.norm(b)
    if nb < _EPS:
        raise ValueError("rot6d columns are parallel")
    c2 = b / nb
    return np.stack([c1, c2, np.cross(c1, c2)], axis=1)


def matrix_to_rot6d(R: np.ndarray) -> np.ndarray:
    """Concatenate the first two columns: [R[:,0], R[:,1]] (internal layout)."""
    R = np.asarray(R, dtype=float)
    return np.concatenate([R[:, 0], R[:, 1]])


def arm_target_to_se3(t: CanonicalArmTarget) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rot6d_to_matrix(t.rot6d)
    T[:3, 3] = t.pos_m
    return T


def se3_to_arm_target(T: np.ndarray, grip_closed: float) -> CanonicalArmTarget:
    T = np.asarray(T, dtype=float)
    return CanonicalArmTarget(
        pos_m=T[:3, 3].copy(), rot6d=matrix_to_rot6d(T[:3, :3]), grip_closed=float(grip_closed)
    )


def validate_chunk(chunk: CanonicalBimanualChunk) -> None:
    """Raise ValueError if the chunk is empty, mismatched, non-finite or out of range."""
    if len(chunk.left) == 0 or len(chunk.right) == 0:
        raise ValueError("chunk is empty")
    if len(chunk.left) != len(chunk.right):
        raise ValueError(f"left/right length mismatch: {len(chunk.left)} vs {len(chunk.right)}")
    if not np.isfinite(chunk.created_monotonic_s):
        raise ValueError(f"created_monotonic_s must be finite, got {chunk.created_monotonic_s}")
    if not np.isfinite(chunk.step_dt_s) or chunk.step_dt_s <= 0:
        raise ValueError(f"step_dt_s must be > 0, got {chunk.step_dt_s}")
    for side, targets in (("left", chunk.left), ("right", chunk.right)):
        for i, t in enumerate(targets):
            pos = np.asarray(t.pos_m, dtype=float)
            if pos.shape != (3,) or not np.all(np.isfinite(pos)):
                raise ValueError(f"{side}[{i}].pos_m must be finite (3,)")
            if not np.isfinite(t.grip_closed) or not 0.0 <= t.grip_closed <= 1.0:
                raise ValueError(f"{side}[{i}].grip_closed out of [0, 1]: {t.grip_closed}")
            rot6d_to_matrix(t.rot6d)  # raises ValueError on bad rot6d
