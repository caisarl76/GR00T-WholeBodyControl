"""Chunk scheduler and Hold state machine for the bimanual VLA adapter.

Works on pinch-TCP poses in the G1 pelvis frame only. Source-frame -> pelvis
conversion happens before chunks reach this module.
"""

from dataclasses import dataclass
import enum
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from gear_sonic.utils.vla_adapter.canonical_types import (
    CanonicalBimanualChunk,
    arm_target_to_se3,
    validate_chunk,
)


_MAX_FUTURE_S = 0.1  # reject chunks stamped further ahead than this


class AdapterState(enum.Enum):
    IDLE_UNSEEDED = "idle_unseeded"
    HOLD = "hold"
    RAMP_TO_TRACK = "ramp_to_track"
    TRACKING = "tracking"
    SAFE_STOP = "safe_stop"


@dataclass(frozen=True)
class TargetPair:
    left: np.ndarray  # (4, 4)
    right: np.ndarray  # (4, 4)
    left_grip: float
    right_grip: float


def _lerp_se3(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """Linear position, slerp rotation."""
    T = np.eye(4)
    T[:3, 3] = (1.0 - w) * a[:3, 3] + w * b[:3, 3]
    rots = Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]]))
    T[:3, :3] = Slerp([0.0, 1.0], rots)([w]).as_matrix()[0]
    return T


def _lerp_pair(a: TargetPair, b: TargetPair, w: float) -> TargetPair:
    return TargetPair(
        left=_lerp_se3(a.left, b.left, w),
        right=_lerp_se3(a.right, b.right, w),
        left_grip=(1.0 - w) * a.left_grip + w * b.left_grip,
        right_grip=(1.0 - w) * a.right_grip + w * b.right_grip,
    )


def _copy_pair(p: TargetPair) -> TargetPair:
    return TargetPair(p.left.copy(), p.right.copy(), p.left_grip, p.right_grip)


def _is_finite(p: TargetPair) -> bool:
    return bool(
        np.all(np.isfinite(p.left))
        and np.all(np.isfinite(p.right))
        and np.isfinite(p.left_grip)
        and np.isfinite(p.right_grip)
    )


def _sample(poses: list[TargetPair], created: float, dt: float, now: float) -> tuple[TargetPair, bool]:
    """Chunk pose at `now` (continuous index, clamped) and whether the chunk has run out."""
    last = len(poses) - 1
    u = min(max((now - created) / dt, 0.0), last)
    i = min(int(u), max(last - 1, 0))
    pose = _lerp_pair(poses[i], poses[i + 1], u - i) if last > 0 else poses[0]
    return pose, u >= last


class ChunkScheduler:
    def __init__(
        self, out_dt_s: float = 0.02, blend_s: float = 0.15, feedback_timeout_s: float = 0.5
    ):
        self.out_dt_s = out_dt_s
        self.blend_s = blend_s
        self.feedback_timeout_s = feedback_timeout_s
        self._state = AdapterState.IDLE_UNSEEDED
        self._last_feedback_t = -math.inf
        self._last_out: TargetPair | None = None  # last emitted target = hold target
        self._chunk: CanonicalBimanualChunk | None = None
        self._poses: list[TargetPair] = []
        self._blend_from: TargetPair | None = None
        self._old: tuple[list[TargetPair], float, float] | None = None
        self._push_t = 0.0

    def on_feedback(self, now: float, current: TargetPair) -> None:
        if not _is_finite(current):
            return  # bad feedback neither seeds nor refreshes the timeout
        self._last_feedback_t = now
        if self._state is AdapterState.IDLE_UNSEEDED:
            self._last_out = _copy_pair(current)
            self._state = AdapterState.HOLD

    def push_chunk(self, chunk: CanonicalBimanualChunk, now: float) -> bool:
        if self._state in (AdapterState.IDLE_UNSEEDED, AdapterState.SAFE_STOP):
            return False
        try:
            validate_chunk(chunk)
        except ValueError:
            return False
        if chunk.frame_convention != "g1_pelvis":
            return False
        if chunk.created_monotonic_s - now > _MAX_FUTURE_S:
            return False
        k_start = math.ceil((now - chunk.created_monotonic_s) / chunk.step_dt_s)
        if k_start >= len(chunk.left):
            return False
        # Switching mid-TRACKING blends from the old chunk's moving sample, not a frozen pose.
        self._old = (
            (self._poses, self._chunk.created_monotonic_s, self._chunk.step_dt_s)
            if self._state is AdapterState.TRACKING and self._chunk is not None
            else None
        )
        self._poses = [
            TargetPair(arm_target_to_se3(l), arm_target_to_se3(r), l.grip_closed, r.grip_closed)
            for l, r in zip(chunk.left, chunk.right)
        ]
        self._chunk = chunk
        self._blend_from = self._last_out
        self._push_t = now
        self._state = AdapterState.RAMP_TO_TRACK
        return True

    def request_hold(self, at: TargetPair | None = None) -> None:
        """TRACKING/RAMP_TO_TRACK/HOLD: drop any chunk and hold at a copy of `at` if finite.

        With `at=None` (or non-finite `at`) hold stays at the last emitted target, which in
        HOLD is a no-op. IDLE_UNSEEDED and SAFE_STOP ignore the call.
        """
        if self._state in (AdapterState.TRACKING, AdapterState.RAMP_TO_TRACK, AdapterState.HOLD):
            if at is not None and _is_finite(at):
                self._last_out = _copy_pair(at)
            self._chunk = None
            self._old = None
            self._state = AdapterState.HOLD

    def request_stop(self) -> None:
        self._chunk = None
        self._old = None
        self._state = AdapterState.SAFE_STOP

    def step(self, now: float) -> tuple[AdapterState, TargetPair | None]:
        if self._state in (AdapterState.IDLE_UNSEEDED, AdapterState.SAFE_STOP):
            return self._state, None
        if now - self._last_feedback_t > self.feedback_timeout_s:
            self.request_stop()
            return self._state, None
        if self._chunk is not None:
            self._last_out, self._state = self._step_chunk(now)
        return self._state, _copy_pair(self._last_out)

    def _step_chunk(self, now: float) -> tuple[TargetPair, AdapterState]:
        # Continuous index into the chunk; steps already in the past are never emitted.
        c = self._chunk
        target, exhausted = _sample(self._poses, c.created_monotonic_s, c.step_dt_s, now)
        w = 1.0 if self.blend_s <= 0 else min(max((now - self._push_t) / self.blend_s, 0.0), 1.0)
        if w < 1.0:
            src = _sample(*self._old, now)[0] if self._old else self._blend_from
            return _lerp_pair(src, target, w), AdapterState.RAMP_TO_TRACK
        self._old = None
        if exhausted:  # chunk exhausted: hold its final target
            self._chunk = None
            return target, AdapterState.HOLD
        return target, AdapterState.TRACKING
