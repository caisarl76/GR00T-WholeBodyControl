"""X-VLA ee6d decoder: (H, 20) model output -> CanonicalBimanualChunk."""

from typing import Literal

import numpy as np

from gear_sonic.utils.vla_adapter.canonical_types import (
    CanonicalArmTarget,
    CanonicalBimanualChunk,
    matrix_to_rot6d,
    rot6d_to_matrix,
)


def matrix_to_xvla_rot6d(R: np.ndarray) -> np.ndarray:
    """X-VLA row-major rot6d: [R00, R01, R10, R11, R20, R21]."""
    return np.asarray(R, dtype=float)[:, :2].reshape(6)


def _arm(row: np.ndarray, grip_binary: bool, one_means_closed: bool) -> CanonicalArmTarget:
    # X-VLA is row-major; the internal rot6d is column-major.
    rot6d = row[3:9].reshape(3, 2).T.reshape(6)
    p = float(row[9])
    g = float(p > 0.5) if grip_binary else float(np.clip(p, 0.0, 1.0))
    if not one_means_closed:
        g = 1.0 - g
    return CanonicalArmTarget(pos_m=row[0:3].copy(), rot6d=rot6d, grip_closed=g)


def decode_xvla_ee6d(
    raw: np.ndarray,
    *,
    created_monotonic_s: float,
    step_dt_s: float,
    pose_mode: Literal["absolute", "delta_chunk_start"],
    grip_binary: bool = True,
    grip_one_means_closed: bool = True,
) -> CanonicalBimanualChunk:
    """Per arm: [0:3] pos, [3:9] rot6d (row-major), [9] grip prob. Left first, then right."""
    if pose_mode not in ("absolute", "delta_chunk_start"):
        raise ValueError(f"unknown pose_mode {pose_mode!r}")
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] != 20:
        raise ValueError(f"raw must have shape (H, 20) with H > 0, got {raw.shape}")
    if not np.all(np.isfinite(raw)):
        raise ValueError("raw contains NaN/Inf")
    return CanonicalBimanualChunk(
        created_monotonic_s=created_monotonic_s,
        step_dt_s=step_dt_s,
        frame_convention="source_base" if pose_mode == "absolute" else "ee_delta_chunk_start",
        left=[_arm(r[:10], grip_binary, grip_one_means_closed) for r in raw],
        right=[_arm(r[10:], grip_binary, grip_one_means_closed) for r in raw],
    )


def apply_delta_chunk(
    chunk: CanonicalBimanualChunk, T_start_left: np.ndarray, T_start_right: np.ndarray
) -> CanonicalBimanualChunk:
    """Turn an "ee_delta_chunk_start" chunk into an absolute "source_base" chunk."""
    if chunk.frame_convention != "ee_delta_chunk_start":
        raise ValueError(f"expected ee_delta_chunk_start, got {chunk.frame_convention}")

    def compose(targets, T0):
        return [
            CanonicalArmTarget(
                pos_m=T0[:3, 3] + t.pos_m,
                rot6d=matrix_to_rot6d(T0[:3, :3] @ rot6d_to_matrix(t.rot6d)),
                grip_closed=t.grip_closed,
            )
            for t in targets
        ]

    return CanonicalBimanualChunk(
        chunk.created_monotonic_s,
        chunk.step_dt_s,
        "source_base",
        compose(chunk.left, np.asarray(T_start_left, dtype=float)),
        compose(chunk.right, np.asarray(T_start_right, dtype=float)),
    )
