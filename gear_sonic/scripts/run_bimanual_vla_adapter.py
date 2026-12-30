"""Bimanual VLA adapter runtime (17D-IK mode): chunks / primitives -> 50 Hz JSON frames for xr_upperbody_bridge.

The adapter never writes Unitree DDS. It publishes `topic + JSON` on ZMQ; the bridge
(`xr_upperbody_bridge.py --source zmq-json --max-joint-step 0.05`) is started separately.
"""

import argparse
import dataclasses
import json
import logging
from pathlib import Path
import signal
import sys
import time

import numpy as np

from gear_sonic.utils.teleop.xr_upperbody_bridge import BridgeConfig, UpperBodyFilter
from gear_sonic.utils.vla_adapter.canonical_types import (
    CanonicalBimanualChunk,
    arm_target_to_se3,
    se3_to_arm_target,
    validate_chunk,
)
from gear_sonic.utils.vla_adapter.chunk_scheduler import AdapterState, ChunkScheduler, TargetPair
from gear_sonic.utils.vla_adapter.decoders import r2si_primitives as prim
from gear_sonic.utils.vla_adapter.decoders.xvla_ee6d import apply_delta_chunk, decode_xvla_ee6d
from gear_sonic.utils.vla_adapter.dex3_pinch_mapper import grip_to_hand_joints
from gear_sonic.utils.vla_adapter.gates import ReachGate, hands_too_close, pose_error
from gear_sonic.utils.vla_adapter.pink_17d_ik import UPPER17_JOINT_NAMES, Pink17DIK, upper17_from_body29
from gear_sonic.utils.vla_adapter.reverse_state_mapper import g1_state_to_target_pair
from gear_sonic.utils.vla_adapter.workspace_mapper import (
    WorkspaceConfig,
    g1_wrist_to_source_tcp,
    load_workspace_config,
    source_tcp_to_g1_wrist,
)

log = logging.getLogger("vla_adapter")

PUBLISH_DT = 0.02  # 50 Hz
MAX_JOINT_STEP = 0.05  # rad per frame; the bridge must run with --max-joint-step 0.05 too
# No seeding while a measured joint is further than this outside the IK limits. Equal to the step limit:
# a joint that is clipped to its limit at the seed then moves at most one filter step; the other joints
# may compensate for it over a few more steps.
SEED_LIMIT_MARGIN = MAX_JOINT_STEP
# Command-vs-measured watchdog: SAFE_STOP when a measured joint stays further than CMD_MEAS_MAX_RAD from
# the value sent for CMD_MEAS_MAX_S without a break (the robot does not follow the adapter).
CMD_MEAS_MAX_RAD = 0.5
CMD_MEAS_MAX_S = 0.5
STOP_FRAMES = 10  # the stop frame is sent on this many consecutive ticks; the bridge ignores the repeats
LOG_PERIOD_S = 1.0  # repeated per-tick messages are logged at most this often
_SIDES = ("left", "right")
_PALM = {s: f"{s}_hand_palm_link" for s in _SIDES}


class AdapterCore:
    """One 50 Hz tick of the adapter, without any ZMQ."""

    def __init__(self, cfg: WorkspaceConfig, ik: Pink17DIK | None = None):
        self.cfg = cfg
        self.ik = ik if ik is not None else Pink17DIK(dt=PUBLISH_DT)
        self.scheduler = ChunkScheduler(out_dt_s=PUBLISH_DT)
        self.filt = UpperBodyFilter(BridgeConfig(max_joint_step=MAX_JOINT_STEP))
        self.gate = ReachGate()  # one gate, fed the larger of the left / right errors
        self.gate_history: list[str] = []
        self.last_log: dict = {}
        self.current_target: TargetPair | None = None  # last emitted TCP target (pelvis frame)
        self.measured: TargetPair | None = None  # last valid measured TCP poses and grips
        self._tcp_inv = {s: np.linalg.inv(cfg.wrist_T_pinch_tcp[s]) for s in _SIDES}
        self._sent: np.ndarray | None = None  # 17D actually sent last (after the filter)
        self._meas17: np.ndarray | None = None  # 17D measured last
        self._grips = (0.0, 0.0)  # grips actually sent last
        self._stops_left = STOP_FRAMES
        self._hold_reason: str | None = None
        self._stop_reason: str | None = None  # why the adapter itself went to SAFE_STOP
        self._mismatch_t: float | None = None  # since when the watchdog sees a deviation above the limit
        self._log_t: dict[str, float] = {}
        # The limits Pink17DIK.seed() clips to (it narrows the model limits in place).
        m = self.ik.model
        idx = [m.joints[m.getJointId(n)].idx_q for n in UPPER17_JOINT_NAMES]
        self._limits = (m.lowerPositionLimit[idx].copy(), m.upperPositionLimit[idx].copy())

    def _log(self, now: float, key: str, level: int, msg: str, *args) -> None:
        """Log, but at most once per LOG_PERIOD_S for each key."""
        if now - self._log_t.get(key, -np.inf) >= LOG_PERIOD_S:
            self._log_t[key] = now
            log.log(level, msg, *args)

    @property
    def seeded(self) -> bool:
        return self._sent is not None

    # ---- input ----

    def to_pelvis(self, chunk: CanonicalBimanualChunk) -> CanonicalBimanualChunk:
        """The chunk as pelvis-frame TCP targets. ValueError if it is not valid or cannot be converted yet."""
        validate_chunk(chunk)
        if chunk.frame_convention == "ee_delta_chunk_start":
            if self.measured is None:
                raise ValueError("a delta chunk needs a measured pose")
            start = {
                s: g1_wrist_to_source_tcp(self.cfg, s, getattr(self.measured, s) @ self._tcp_inv[s]) for s in _SIDES
            }
            chunk = apply_delta_chunk(chunk, start["left"], start["right"])
        if chunk.frame_convention == "source_base":
            chunk = CanonicalBimanualChunk(
                chunk.created_monotonic_s,
                chunk.step_dt_s,
                "g1_pelvis",
                *([self._src_to_pelvis(s, t) for t in getattr(chunk, s)] for s in _SIDES),
            )
        return chunk

    def push_chunk(self, chunk: CanonicalBimanualChunk, now: float) -> bool:
        """Convert the chunk to pelvis-frame TCP targets and hand it to the scheduler."""
        try:
            chunk = self.to_pelvis(chunk)
        except ValueError as e:
            log.warning("chunk rejected: %s", e)
            return False
        # The reach gate is not reset here: its streak must survive chunks that arrive faster than it counts.
        return self.scheduler.push_chunk(chunk, now)

    def _src_to_pelvis(self, side, target):
        wrist = source_tcp_to_g1_wrist(self.cfg, side, arm_target_to_se3(target))
        return se3_to_arm_target(wrist @ self.cfg.wrist_T_pinch_tcp[side], target.grip_closed)

    def _on_feedback(self, now: float, feedback: dict | None) -> None:
        if feedback is None:
            return
        try:
            # Body: same field and fallback as the bridge / standing_reset; MuJoCo joint order, 29 + 7 + 7.
            # Hands: only *_hand_q is the Dex3 state. *_hand_q_measured is the deploy's hand command echo
            # (a fist when no hand command is active) and is never read.
            body = feedback.get("body_q_measured", feedback.get("body_q"))
            pair = g1_state_to_target_pair(
                self.ik, self.cfg, body, feedback.get("left_hand_q"), feedback.get("right_hand_q")
            )
        except (ValueError, TypeError, AttributeError) as e:
            # Bad feedback = no feedback: no seed, no refresh; the stale timeout leads to SAFE_STOP.
            self._log(now, "feedback", logging.WARNING, "feedback ignored: %s", e)
            return
        upper17 = np.asarray(upper17_from_body29(np.asarray(body, dtype=float)))
        if self._sent is None:
            lo, hi = self._limits
            over = np.maximum(lo - upper17, upper17 - hi)
            j = int(np.argmax(over))
            if over[j] > SEED_LIMIT_MARGIN:
                # Seeding here would clip the IK seed and drive the joint to the limit with no command.
                self._log(
                    now, "seed", logging.ERROR,
                    "not started: measured %s = %.3f rad is outside the adapter limit [%.3f, %.3f]; move the robot inside",
                    UPPER17_JOINT_NAMES[j], upper17[j], lo[j], hi[j],
                )  # fmt: skip
                return
            self.ik.seed(upper17)
            self.filt.seed(upper17)
            self._sent = self.filt.current_position().astype(float)
        self.measured = pair
        self._meas17 = upper17
        # The seed grip is open (0): before any hand command the deploy reports a default fist, which would read as
        # grip 1.0 and make the first frame command a full pinch. self.measured keeps the measured grips.
        self.scheduler.on_feedback(now, TargetPair(pair.left, pair.right, 0.0, 0.0))

    def _robot_does_not_follow(self, now: float) -> bool:
        """Watchdog: True once a measured joint was further than CMD_MEAS_MAX_RAD from the value sent
        for CMD_MEAS_MAX_S without a break."""
        err = np.abs(self._meas17 - self._sent)
        j = int(np.argmax(err))
        if not err[j] > CMD_MEAS_MAX_RAD:
            self._mismatch_t = None
            return False
        if self._mismatch_t is None:
            self._mismatch_t = now
        if now - self._mismatch_t < CMD_MEAS_MAX_S:
            return False
        log.error(
            "SAFE_STOP: the robot does not follow the adapter: %s measured %.3f rad, sent %.3f rad "
            "(more than %.2f rad apart for %.2f s)",
            UPPER17_JOINT_NAMES[j], self._meas17[j], self._sent[j], CMD_MEAS_MAX_RAD, CMD_MEAS_MAX_S,
        )  # fmt: skip
        return True

    # ---- output ----

    def tick(self, now: float, feedback: dict | None) -> dict | None:
        """Run one 50 Hz step. Returns the JSON frame for the bridge, or None. Never raises."""
        try:
            return self._tick(now, feedback)
        except Exception:  # an unknown fault must not kill the loop or keep the arms moving
            log.exception("tick failed; going to SAFE_STOP")
            self.scheduler.request_stop()
            return self._stopped(now)

    def _stopped(self, now: float, state: AdapterState = AdapterState.SAFE_STOP) -> dict | None:
        """IDLE_UNSEEDED: nothing. SAFE_STOP: the stop frame on STOP_FRAMES ticks, then nothing."""
        frame = None
        if state is AdapterState.SAFE_STOP and self._sent is not None and self._stops_left > 0:
            self._stops_left -= 1
            frame = self._frame(stop=True)
        self.last_log = {"t": now, "state": state.name, "hold_reason": self._stop_reason, "stop": frame is not None}
        return frame

    def _frame(self, stop: bool) -> dict:
        return {
            "upper_body_position": [float(x) for x in self._sent],
            "upper_body_velocity": [0.0] * 17,
            "left_hand_joints": grip_to_hand_joints("left", self._grips[0]).tolist(),
            "right_hand_joints": grip_to_hand_joints("right", self._grips[1]).tolist(),
            "mode": 0,
            "movement": [0.0, 0.0, 0.0],
            "speed": 0.0,
            "stop": stop,
        }

    def _errors(self, wrist: dict, q: np.ndarray) -> tuple[dict, dict]:
        e = {s: pose_error(wrist[s], T) for s, T in zip(_SIDES, self.ik.fk_wrists(q))}
        return {s: e[s][0] for s in _SIDES}, {s: e[s][1] for s in _SIDES}

    def _tick(self, now: float, feedback: dict | None) -> dict | None:
        self._on_feedback(now, feedback)
        if self._sent is not None and self._stop_reason is None and self._robot_does_not_follow(now):
            self._stop_reason = "cmd_meas_mismatch"
            self.scheduler.request_stop()
        state, target = self.scheduler.step(now)
        if target is None:
            return self._stopped(now, state)

        wrist = {s: getattr(target, s) @ self._tcp_inv[s] for s in _SIDES}
        hold_reason, gate, e_ik = None, "hold", ({}, {})
        t0 = time.perf_counter()
        try:
            q_ik = np.asarray(self.ik.solve(wrist["left"], wrist["right"]), dtype=float)
            if not np.all(np.isfinite(q_ik)):
                raise ValueError("IK returned a non-finite joint value")
        except Exception as e:  # Pink NoSolutionFound, non-finite target, ...
            self._log(now, "ik", logging.WARNING, "IK failed, holding: %s", e)
            q_ik, hold_reason = None, "ik_error"
        ik_ms = (time.perf_counter() - t0) * 1e3

        palm_dist = None
        if q_ik is not None:
            cand = self.filt.apply(q_ik).astype(float)
            e_ik = self._errors(wrist, q_ik)
            palms = [self.ik.fk_frame(cand, _PALM[s])[:3, 3] for s in _SIDES]
            palm_dist = float(np.linalg.norm(palms[0] - palms[1]))
            if hands_too_close(*palms):
                hold_reason = "hands_too_close"  # the candidate is not sent
            else:
                self._sent = cand
                self._grips = (target.left_grip, target.right_grip)
        # Residual of the values actually sent (after the rate limit), not of the IK output.
        e_pos, e_rot = self._errors(wrist, self._sent)
        if hold_reason is None:
            # np.max keeps a NaN on either side (the builtin max can hide it); the gate holds on NaN.
            gate = self.gate.update(float(np.max(list(e_pos.values()))), float(np.max(list(e_rot.values()))))
            if gate == "hold":
                hold_reason = "reach"

        self.current_target = target
        if hold_reason is not None:
            state = self._hold_here()
            if self._hold_reason is None:
                log.warning("fault hold (%s): holding at the pose last sent", hold_reason)
        self._hold_reason = hold_reason
        self.gate_history.append(gate)
        self.last_log = {
            "t": now,
            "state": state.name,
            "e_pos_ik": e_ik[0],
            "e_rot_ik": e_ik[1],
            "e_pos_sent": e_pos,
            "e_rot_sent": e_rot,
            "gate": gate,
            "hold_reason": hold_reason,
            "palm_dist": palm_dist,
            "ik_ms": ik_ms,
            "target_tcp": {s: getattr(target, s).tolist() for s in _SIDES},
            "target_wrist": {s: wrist[s].tolist() for s in _SIDES},
            "grip": {"left": self._grips[0], "right": self._grips[1]},
            "upper_body_position": [float(x) for x in self._sent],
            "stop": False,
        }
        return self._frame(stop=False)

    def _hold_here(self) -> AdapterState:
        """Latch HOLD at the pose actually sent, so the arms stop instead of chasing the old target."""
        wl, wr = self.ik.fk_wrists(self._sent)
        held = TargetPair(
            wl @ self.cfg.wrist_T_pinch_tcp["left"], wr @ self.cfg.wrist_T_pinch_tcp["right"], *self._grips
        )
        self.scheduler.request_hold(at=held)  # also moves the hold target when already in HOLD
        self.ik.seed(self._sent)
        self.filt.seed(self._sent)
        self.current_target = held
        return AdapterState.HOLD


# ---- sources ----


def _array(op: dict, key: str, shape: tuple) -> np.ndarray:
    a = np.asarray(op[key], dtype=float)
    if a.shape != shape or not np.all(np.isfinite(a)):
        raise ValueError(f"{key!r} must be finite with shape {shape}")
    return a


def primitive_chunk(cfg: WorkspaceConfig, op: dict, current: TargetPair, now: float) -> CanonicalBimanualChunk:
    """One primitive line -> pelvis-frame chunk. Poses are 4x4 in the pelvis frame.

    move_tcp {side, T}   move_ee {side, T (wrist)}   shift_ee {side, dxyz}   rotate_ee {side, rotvec}
    grip {side, closed[, duration_s]}   wait {seconds}
    """
    try:
        kind, side = op["op"], op.get("side")
        if kind == "move_tcp":
            return prim.move_tcp(current, side, _array(op, "T", (4, 4)), now)
        if kind == "move_ee":
            if side not in _SIDES:  # checked here because the config is indexed with it
                raise ValueError(f"side must be 'left' or 'right', got {side!r}")
            return prim.move_ee(current, side, _array(op, "T", (4, 4)), cfg.wrist_T_pinch_tcp[side], now)
        if kind == "shift_ee":
            return prim.shift_ee(current, side, _array(op, "dxyz", (3,)), now)
        if kind == "rotate_ee":
            return prim.rotate_ee(current, side, _array(op, "rotvec", (3,)), now)
        if kind == "grip":
            return prim.grip(current, side, float(op["closed"]), now, float(op.get("duration_s", 0.5)))
        if kind == "wait":
            return prim.wait(current, float(op["seconds"]), now)
    except (KeyError, TypeError) as e:
        raise ValueError(f"bad primitive {op!r}: {e!r}") from e
    raise ValueError(f"unknown op {kind!r}")


def load_primitives(cfg: WorkspaceConfig, path: str | Path) -> list[tuple[int, dict]]:
    """Read a primitives JSONL file as (line number, op); every line is built once from a dummy pose as a check."""
    dummy = TargetPair(np.eye(4), np.eye(4), 0.0, 0.0)
    ops = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            op = json.loads(line)
            validate_chunk(primitive_chunk(cfg, op, dummy, 0.0))
        except (ValueError, AttributeError) as e:
            raise ValueError(f"{path}:{n}: {e}") from e
        ops.append((n, op))
    if not ops:
        raise ValueError(f"{path}: no primitives")
    return ops


class PrimitiveFeeder:
    """Push one primitive at a time, each after the previous one ended in HOLD. Call `step` after every tick."""

    def __init__(self, cfg: WorkspaceConfig, ops: list[tuple[int, dict]], reanchor_measured: bool = False):
        self.cfg = cfg
        self.pending = list(ops)
        self.reanchor_measured = reanchor_measured
        self.line: int | None = None  # line being executed
        self.aborted_line: int | None = None  # set once; the rest of the file is then dropped

    def _abort(self, line: int, why: str) -> None:
        self.aborted_line = line
        log.warning("primitive line %d aborted (%s); %d later lines dropped", line, why, len(self.pending))
        self.pending = []

    def step(self, core: AdapterCore, now: float) -> None:
        if self.aborted_line is not None or core.last_log.get("state") != "HOLD":
            return
        reason = core.last_log.get("hold_reason")
        if reason:  # never continue a sequence from a pose the script did not plan
            if self.line is None and self.pending:  # fault before the next line could start
                self.line = self.pending.pop(0)[0]
            if self.line is not None:
                self._abort(self.line, reason)
            return
        if not self.pending:
            self.line = None
            return
        self.line, op = self.pending.pop(0)
        start = core.current_target
        # Only the start of an absolute move is re-anchored. wait / grip / relative moves keep the pose last
        # commanded; re-anchoring them would add the tracking error (e.g. arm sag) to the command every line.
        if self.reanchor_measured and op["op"] in ("move_tcp", "move_ee"):
            m = core.measured
            start = TargetPair(m.left, m.right, start.left_grip, start.right_grip)
        try:
            ok = core.push_chunk(primitive_chunk(self.cfg, op, start, now), now)
        except ValueError as e:
            log.error("%s", e)
            ok = False
        if ok:
            log.info("primitive line %d: %s", self.line, op)
        else:
            self._abort(self.line, "chunk rejected")


def load_replay(cfg: WorkspaceConfig, path: str | Path) -> dict:
    """Read a replay npz (raw (H, 20), step_dt_s, pose_mode) as decode_xvla_ee6d keyword arguments."""
    with np.load(path, allow_pickle=False) as data:
        kw = {"raw": data["raw"], "step_dt_s": float(data["step_dt_s"]), "pose_mode": str(data["pose_mode"])}
    if kw["pose_mode"] != cfg.pose_mode:
        raise ValueError(f"{path}: pose_mode {kw['pose_mode']!r} does not match the config ({cfg.pose_mode!r})")
    validate_chunk(decode_xvla_ee6d(created_monotonic_s=0.0, **kw))
    return kw


def replay_approach(core: AdapterCore, first: CanonicalBimanualChunk, now: float) -> CanonicalBimanualChunk:
    """Speed-limited move (move_tcp profile) of both arms from the current target to the first pose of `first`
    (the replay, already resolved to pelvis-frame targets)."""
    cur = core.current_target
    left = prim.move_tcp(cur, "left", arm_target_to_se3(first.left[0]), now).left
    right = prim.move_tcp(cur, "right", arm_target_to_se3(first.right[0]), now).right
    n = max(len(left), len(right))  # the arm that arrives first waits at its end pose
    left, right = left + left[-1:] * (n - len(left)), right + right[-1:] * (n - len(right))
    return CanonicalBimanualChunk(now, prim.DT, "g1_pelvis", left, right)


# ---- process ----


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", help="workspace yaml")
    p.add_argument("--source", choices=("replay", "primitives"))
    p.add_argument("--input", help="replay: npz (raw, step_dt_s, pose_mode); primitives: JSONL")
    p.add_argument("--feedback-host", default="localhost")
    p.add_argument("--feedback-port", type=int, default=5557)
    p.add_argument("--pub-port", type=int, default=5560)
    p.add_argument("--pub-topic", default="xr_teleop")
    p.add_argument("--log", help="JSONL, one line per tick (required unless --record-only)")
    p.add_argument("--allow-uncalibrated", action="store_true", help="start even if the config says calibrated: false")
    p.add_argument("--record-feedback", help="JSONL, every received feedback message with its receive time")
    p.add_argument("--record-only", action="store_true", help="publish nothing; only record feedback")
    p.add_argument(
        "--reanchor-measured", action="store_true", help="move_tcp / move_ee primitives start from the measured pose"
    )
    return p


def _fail(msg: str) -> int:
    print(f"[vla_adapter] ERROR: {msg}", file=sys.stderr)
    return 2


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    # All config and input checks happen here, before any socket is opened.
    cfg = ops = replay = None
    if args.record_only:
        if not args.record_feedback:
            return _fail("--record-only needs --record-feedback")
    else:
        missing = [f"--{k}" for k in ("config", "source", "input", "log") if getattr(args, k) is None]
        if missing:
            return _fail(f"missing {', '.join(missing)}")
        try:
            cfg = load_workspace_config(args.config)
            if not cfg.calibrated and not args.allow_uncalibrated:
                return _fail(f"{args.config} is not calibrated; pass --allow-uncalibrated to run anyway")
            if args.source == "primitives":
                ops = load_primitives(cfg, args.input)
            else:
                replay = load_replay(cfg, args.input)
        except (OSError, ValueError, KeyError, TypeError) as e:
            return _fail(f"{type(e).__name__}: {e}")
    logging.basicConfig(level=logging.INFO, format="[vla_adapter] %(message)s")
    return _run(args, cfg, ops, replay)


def run_loop(
    core: AdapterCore | None,
    get_msg,
    send,
    tick_log,
    fb_log=None,
    feeder: PrimitiveFeeder | None = None,
    replay: dict | None = None,
    max_ticks: int | None = None,
    clock=time.monotonic,
    sleep=time.sleep,
) -> int:
    """The 50 Hz loop without sockets. Exit code: 0 = ended by Ctrl+C / max_ticks, 1 = SAFE_STOP or an
    exception, 3 = a fault hold or a rejected chunk happened (the adapter keeps holding until the loop ends),
    or the adapter never seeded. Every stop (Ctrl+C, SAFE_STOP, exception) sends the stop frame on
    STOP_FRAMES ticks before the loop returns."""
    # replay_stage: 0 = approach not pushed yet, 1 = approaching the first replay pose, 2 = replay pushed
    code, replay_stage, faulted, ticks = 0, 0, False, 0

    def stop():
        if core is not None:
            core.scheduler.request_stop()
            left = STOP_FRAMES  # the core sends STOP_FRAMES stop frames in total, then None
            while left:
                try:  # a second Ctrl+C / SIGTERM must not cut the stop frames short
                    left -= 1
                    send(core.tick(clock(), None))
                    sleep(PUBLISH_DT)
                except KeyboardInterrupt:
                    log.warning("signal during stop: finishing the stop frames first")
            try:
                tick_log.write(json.dumps(core.last_log) + "\n")
            except Exception:
                log.exception("could not write the last log line")

    next_t = clock()
    try:
        while max_ticks is None or ticks < max_ticks:
            ticks += 1
            now = clock()
            msg = get_msg()
            if msg is not None and fb_log is not None:
                fb_log.write(json.dumps({**msg, "t": now}, default=lambda o: o.tolist()) + "\n")
            if core is not None:
                send(core.tick(now, msg))
                tick_log.write(json.dumps(core.last_log) + "\n")
                state = core.last_log["state"]
                if state == "SAFE_STOP":
                    log.error("SAFE_STOP (feedback lost or fault); exiting")
                    code = 1
                    stop()  # the rest of the stop frames
                    break
                faulted = faulted or bool(core.last_log.get("hold_reason"))
                if feeder is not None:
                    feeder.step(core, now)
                elif state == "HOLD" and replay is not None and replay_stage < 2 and not faulted:
                    # First HOLD (after the first feedback): approach the first replay pose. Next HOLD: the
                    # approach ended without a fault hold, so push the replay, stamped now.
                    try:
                        if replay_stage == 0:  # resolve once: a delta replay must not be re-anchored after the approach
                            resolved = core.to_pelvis(decode_xvla_ee6d(created_monotonic_s=now, **replay))
                            chunk = replay_approach(core, resolved, now)
                        else:
                            chunk = dataclasses.replace(resolved, created_monotonic_s=now)
                        ok = core.push_chunk(chunk, now)
                    except ValueError as e:
                        log.warning("%s", e)
                        ok = False
                    replay_stage += 1
                    if ok:
                        log.info("replay approach started" if replay_stage == 1 else "replay chunk accepted")
                    else:
                        log.warning("replay chunk REJECTED; holding")
                        faulted = True
            next_t = max(next_t + PUBLISH_DT, clock())  # after a late tick: go on from now, no catch-up burst
            sleep(max(0.0, next_t - clock()))
    except KeyboardInterrupt:
        stop()
    except Exception:  # feedback source, log file, source feeding: stop the robot, do not just die
        log.exception("adapter loop failed; sending stop")
        stop()
        code = 1
    if code == 0 and (faulted or (feeder is not None and feeder.aborted_line is not None)):
        code = 3
    if code == 0 and core is not None and not core.seeded:
        log.error("the adapter never seeded (no usable feedback inside the joint limits); nothing was published")
        code = 3
    return code


def _run(args, cfg, ops, replay) -> int:
    import zmq

    from gear_sonic.utils.data_collection.zmq_state_subscriber import ZMQStateSubscriber

    core = None if args.record_only else AdapterCore(cfg)
    sub = ZMQStateSubscriber(args.feedback_host, args.feedback_port)
    pub = None
    if core is not None:
        pub = zmq.Context.instance().socket(zmq.PUB)
        pub.bind(f"tcp://*:{args.pub_port}")
    # Line buffered: the logs must survive a SIGKILL (kill gate).
    tick_log = open(args.log, "w", buffering=1) if core is not None else None
    fb_log = open(args.record_feedback, "w", buffering=1) if args.record_feedback else None
    topic = args.pub_topic.encode()

    def send(frame):
        if frame is not None:
            pub.send(topic + json.dumps(frame).encode())

    feeder = PrimitiveFeeder(cfg, ops, args.reanchor_measured) if ops else None
    for sig in (signal.SIGTERM, signal.SIGHUP):  # stop like Ctrl+C: KeyboardInterrupt -> stop frames
        signal.signal(sig, signal.default_int_handler)
    try:
        return run_loop(core, sub.get_msg, send, tick_log, fb_log, feeder, replay)
    finally:
        if pub is not None:
            pub.close(linger=200)  # let the stop frame out
        sub.close()
        for f in (tick_log, fb_log):
            if f is not None:
                f.close()


if __name__ == "__main__":
    raise SystemExit(main())
