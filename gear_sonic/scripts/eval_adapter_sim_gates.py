"""Phase 0 (2) + Phase 1 sim gates for the bimanual VLA adapter, judged from recorded logs.

    eval_adapter_sim_gates.py <gate> --adapter-log <jsonl> --feedback-log <jsonl> --out <json>
                              [--base-truth <jsonl>] [--kill-time T] [--min-segments N]
    eval_adapter_sim_gates.py step --adapter-log <jsonl> --out <json> [--received-log <jsonl> --feedback-log <jsonl>]
    eval_adapter_sim_gates.py grasp --trials <json> --out <json>

step with --received-log also judges what the deploy received: the handover step from its last upper-body
reference (the bridge's last upper_body_position if one came within 1 s, else body_q_target from --feedback-log)
to the first received adapter frame, and every consecutive received frame.

Inputs: the adapter tick log (`run_bimanual_vla_adapter.py --log`) and the feedback record
(`--record-feedback` / `--record-only`). Both use the same monotonic clock (`t`), so `--kill-time`
is a value of that clock. The report is written to --out; exit 0 = PASS, 1 = FAIL. Missing file, missing
field, too short a window or too few samples (or any error while reading) = FAIL with
"reason": "evidence_missing"; the report is always overwritten, so an old PASS never survives.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from gear_sonic.utils.teleop.xr_upperbody_bridge import DEPLOY_PLANNER_TIMEOUT_S, G1_UPPER_BODY_JOINT_INDICES
from gear_sonic.utils.vla_adapter.gates import pose_error
from gear_sonic.utils.vla_adapter.pink_17d_ik import UPPER17_JOINT_NAMES, Pink17DIK

POS_P95_M, ROT_P95_DEG, IK_P99_MS = 0.025, 10.0, 5.0  # tracking
STILL_S = 0.5  # target must be unchanged for this long before its error counts
JUDGE_S = 0.5  # ... and only this much feedback after that is judged, so every target weighs the same
MIN_TRACK_SAMPLES = 25  # feedback samples in still segments
DISTINCT_POS_M, DISTINCT_ROT_DEG = 0.005, 1.0  # a still segment counts if its target moved this much
HOLD_S, HOLD_DRIFT_M, HOLD_BASE_XY_M = 10.0, 0.01, 0.03
KILL_S, KILL_LAST_TICK_S = 5.0, 0.1  # kill window; the last adapter tick must be this close before --kill-time
STAND_Z_M, LOW_Z_RATIO = 0.6, 0.8  # standing at the window start = z >= 0.6 m; "low" = below 80 % of that start z
FALL_TILT_RAD, QUAT_NORM_TOL = 0.5, 1e-3
MAX_STEP_RAD, STEP_TOL, MIN_STEP_TICKS = 0.05, 1e-6, 50  # STEP_TOL: float error of the filter's clip
GRASP_TRIALS, GRASP_SUCCESS, GRASP_LIFT_M, GRASP_HOLD_S = 10, 8, 0.05, 3.0
MIN_DISTINCT = 3  # a measured stream must show at least this many distinct values over its window
MIN_SEG_SAMPLES = 5  # feedback samples a judged still segment needs
EDGE_TOL_S, MAX_GAP_S = 0.1, 0.1  # a window must start / end within EDGE_TOL_S of its edges and have no gap >= MAX_GAP_S
TRACK_START_M = 0.05  # hold, kill: the measured wrists must be this close to the adapter target at the window start
_SIDES = ("left", "right")
_FALL = {"stand_z_m": STAND_Z_M, "low_z_ratio": LOW_Z_RATIO, "fall_tilt_rad": FALL_TILT_RAD, "track_start_m": TRACK_START_M}
THRESHOLDS = {  # written to every report of the gate, also to a FAIL and to evidence_missing
    "tracking": {"pos_p95_m": POS_P95_M, "rot_p95_deg": ROT_P95_DEG, "ik_ms_p99": IK_P99_MS, "still_s": STILL_S, "judge_s": JUDGE_S},
    "hold": {"hold_s": HOLD_S, "wrist_drift_m": HOLD_DRIFT_M, "base_xy_m": HOLD_BASE_XY_M, **_FALL},
    "step": {"max_step_rad": MAX_STEP_RAD},
    "kill": {"kill_s": KILL_S, **_FALL},
    "grasp": {"successes": GRASP_SUCCESS, "lift_m": GRASP_LIFT_M, "hold_s": GRASP_HOLD_S},
}


def _write(out, report, rc):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return rc


def _missing(what):
    raise ValueError(what)


def _read_jsonl(path, opt, tolerate_torn_tail=False):
    if path is None:
        _missing(f"{opt} is required for this gate")
    if not Path(path).is_file():
        _missing(f"log not found: {path}")
    lines = [line for line in Path(path).read_text().splitlines() if line.strip()]
    recs = []
    for i, line in enumerate(lines):
        try:
            recs.append(json.loads(line))
        except ValueError:
            if not (tolerate_torn_tail and i == len(lines) - 1):  # a SIGKILL can tear the last line
                raise
    if not recs or not all(isinstance(r, dict) for r in recs):
        _missing(f"{path}: empty or not one JSON object per line")
    return recs


def _column(recs, key, shape, what):
    """Stack recs[*][key] into a finite float array of shape (n, *shape); every record must have it."""
    if any(key not in r or r[key] is None for r in recs):
        _missing(f"{what}: field {key!r} missing")
    a = np.array([r[key] for r in recs], dtype=float)
    if a.shape != (len(recs), *shape) or not np.all(np.isfinite(a)):
        _missing(f"{what}: field {key!r} must be finite with shape {shape}")
    return a


def _window(t, t0, dur, what):
    """Mask of the samples in [t0, t0 + dur]; the window must really be covered, without gaps."""
    m = (t >= t0) & (t <= t0 + dur)
    if m.sum() < 2 or t[m][0] > t0 + EDGE_TOL_S or t[m][-1] < t0 + dur - EDGE_TOL_S:
        _missing(f"{what}: no samples covering [{t0:.2f}, {t0 + dur:.2f}] s")
    if np.diff(t[m]).max() >= MAX_GAP_S:
        _missing(f"{what}: gap of {np.diff(t[m]).max():.2f} s inside [{t0:.2f}, {t0 + dur:.2f}] s")
    return m


def _n_distinct(a):
    return len(np.unique(np.asarray(a).reshape(len(a), -1), axis=0))


def _feedback(args):
    return _read_jsonl(args.feedback_log, "--feedback-log")


def _verdict(gate, failed, **metrics):
    return {"gate": gate, "verdict": "FAIL" if failed else "PASS", "failed": failed, **metrics}


def _fall_and_ground(args, fb, t0, dur):
    """Fall check from the IMU quaternion and pelvis height / motion from --base-truth, over [t0, t0 + dur].

    `base_trans_measured` is a fixed default in the deploy (output_interface.hpp:191), never read here.
    `base_quat_measured` is the IMU quaternion, order w, x, y, z (output_interface.hpp:192, state_logger.hpp:24).
    Returns (metrics, failed names, mask of the feedback samples in the window).
    """
    t_fb = _column(fb, "t", (), "feedback log")
    m = _window(t_fb, t0, dur, "feedback log")
    q = _column([r for r, k in zip(fb, m) if k], "base_quat_measured", (4,), "feedback log")
    if np.abs(np.linalg.norm(q, axis=1) - 1.0).max() > QUAT_NORM_TOL:
        _missing("base_quat_measured is not a unit quaternion")
    if _n_distinct(q) < MIN_DISTINCT:
        _missing("base_quat_measured has fewer than 3 distinct values over the window: not a measurement")
    tilt = np.arccos(np.clip(1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1.0, 1.0))  # body z vs world up
    truth = _read_jsonl(args.base_truth, "--base-truth")
    t_b, pos = _column(truth, "t", (), "base truth"), _column(truth, "pos", (3,), "base truth")
    mb = _window(t_b, t0, dur, "base truth")
    p = pos[mb]
    if _n_distinct(p) < MIN_DISTINCT:
        _missing("base truth has fewer than 3 distinct positions over the window: not a measurement")
    standing = bool(p[0, 2] >= STAND_Z_M)
    low = int((p[:, 2] < LOW_Z_RATIO * p[0, 2]).sum())
    xy = float(np.linalg.norm(p[:, :2] - p[0, :2], axis=1).max())
    fall_frames = int((tilt > FALL_TILT_RAD).sum())
    failed = [n for n, bad in (("not_standing_at_start", not standing), ("low_z_frames", low > 0), ("fall_tilt", fall_frames > 0)) if bad]
    return {"max_tilt_rad": float(tilt.max()), "fall_frames": fall_frames, "start_z_m": float(p[0, 2]), "low_z_frames": low, "base_xy_m": xy}, failed, m


def _measured_wrists(fb, ik, what):
    """FK wrist poses (left, right) of every feedback sample's measured upper body."""
    body = np.array([r.get("body_q_measured", r.get("body_q")) for r in fb], dtype=object)
    if any(b is None for b in body):
        _missing(f"{what}: field 'body_q_measured' missing")
    out = []
    for b in body:
        b = np.asarray(b, dtype=float)
        if b.ndim != 1 or b.size <= max(G1_UPPER_BODY_JOINT_INDICES) or not np.all(np.isfinite(b)):
            _missing(f"{what}: 'body_q_measured' must be a finite vector of >= 29 joints")
        out.append(ik.fk_wrists(b[G1_UPPER_BODY_JOINT_INDICES]))
    return out


def _require_tracking(tick, fb_rec, ik):
    """The robot must be where the adapter put it when the window starts: without that, a robot that
    stands still for its own reasons would pass the hold and kill gates."""
    if tick.get("target_wrist") is None:
        _missing("the adapter tick at the window start has no target_wrist")
    measured = _measured_wrists([fb_rec], ik, "feedback log")[0]
    d = max(float(np.linalg.norm(np.asarray(tick["target_wrist"][s], dtype=float)[:3, 3] - T[:3, 3])) for s, T in zip(_SIDES, measured))
    if not d <= TRACK_START_M:  # also catches NaN
        _missing(f"the robot was not tracking the adapter: a measured wrist is {d:.3f} m from the last target_wrist "
                 f"at the window start (limit {TRACK_START_M} m)")  # fmt: skip


def gate_tracking(args):
    ad, fb = _read_jsonl(args.adapter_log, "--adapter-log"), _feedback(args)
    ik_ms = np.array([r["ik_ms"] for r in ad if r.get("ik_ms") is not None], dtype=float)
    if ik_ms.size == 0 or not np.all(np.isfinite(ik_ms)):
        _missing("adapter log has no finite ik_ms")
    ticks = [r for r in ad if r.get("target_wrist") is not None]
    if not ticks:
        _missing("adapter log has no target_wrist")
    if any("hold_reason" not in r for r in ticks):
        _missing("adapter log ticks lack hold_reason")
    faults = [r["hold_reason"] for r in ad if r.get("hold_reason")]  # all ticks, not only those with a target
    if faults:  # after a fault the runtime re-latches the target to the pose sent: the rest of the log proves nothing
        return {"gate": "tracking", "verdict": "FAIL", "reason": "fault_hold_in_run", "failed": ["fault_hold_in_run"],
                "n_fault_ticks": len(faults), "first_reason": faults[0]}  # fmt: skip
    t_ad = _column(ticks, "t", (), "adapter log")
    M = np.array([np.concatenate([np.ravel(r["target_wrist"][s]) for s in _SIDES]) for r in ticks], dtype=float)
    if M.shape[1] != 32 or not np.all(np.isfinite(M)):
        _missing("target_wrist must be finite 4x4 matrices for both sides")
    # Segments where the target does not change; judge a capped slice of feedback after STILL_S inside each.
    bounds = [0]
    for i in range(1, len(ticks)):
        if np.abs(M[i] - M[bounds[-1]]).max() > 1e-6:
            bounds.append(i)
    bounds.append(len(ticks))
    segs = [(t_ad[a], t_ad[b - 1], M[a]) for a, b in zip(bounds, bounds[1:]) if t_ad[b - 1] - t_ad[a] >= STILL_S]
    excl = sorted({int(x) for x in (args.exclude_segments or "").split(",") if x.strip()})
    if any(not 0 <= k < len(segs) for k in excl):
        _missing(f"--exclude-segments {excl} outside the {len(segs)} still segments")
    t_fb = _column(fb, "t", (), "feedback log")
    ik = Pink17DIK()
    pos, rot, per_seg, distinct, prev = [], [], [], 0, None
    for k, (t0, t1, row) in enumerate(segs):
        target = [row[:16].reshape(4, 4), row[16:].reshape(4, 4)]
        if k in excl:  # target judged unreachable (e.g. the hand inside the thigh): not judged, listed in the report
            prev = target
            continue
        moved = prev is not None and any(
            pose_error(a, b)[0] > DISTINCT_POS_M or np.degrees(pose_error(a, b)[1]) > DISTINCT_ROT_DEG for a, b in zip(prev, target)
        )
        prev = target
        idx = np.flatnonzero((t_fb >= t0 + STILL_S) & (t_fb <= min(t1, t0 + STILL_S + JUDGE_S)))
        if t1 - t0 > STILL_S + 0.1 and (idx.size < MIN_SEG_SAMPLES or np.diff(t_fb[idx]).max() >= MAX_GAP_S):
            _missing(f"still segment at t={t0:.2f} s has {idx.size} feedback samples (need {MIN_SEG_SAMPLES}, gaps < {MAX_GAP_S} s)")
        if idx.size == 0:
            continue
        sp, sr = [], []
        for T_meas in _measured_wrists([fb[i] for i in idx], ik, "feedback log"):
            e = [pose_error(T, A) for T, A in zip(target, T_meas)]
            sp.append(max(x[0] for x in e))
            sr.append(np.degrees(max(x[1] for x in e)))
        pos += sp
        rot += sr
        distinct += int(moved)
        per_seg.append({"idx": k, "t": float(t0), "pos_m_max": max(sp), "pos_m_median": float(np.median(sp)),
                        "rot_deg_max": max(sr), "rot_deg_median": float(np.median(sr))})  # fmt: skip
    if len(pos) < MIN_TRACK_SAMPLES:
        _missing(f"only {len(pos)} feedback samples in still segments ({len(segs)} segments), need {MIN_TRACK_SAMPLES}")
    if distinct < args.min_segments:
        _missing(f"only {distinct} still segments with a new target, need {args.min_segments}")
    p95, r95, k99 = float(np.percentile(pos, 95)), float(np.percentile(rot, 95)), float(np.percentile(ik_ms, 99))
    bad_seg = any(s["pos_m_median"] > POS_P95_M or s["rot_deg_median"] > ROT_P95_DEG for s in per_seg)
    failed = [n for n, bad in (("pos_p95", p95 > POS_P95_M), ("rot_p95", r95 > ROT_P95_DEG), ("ik_ms_p99", k99 >= IK_P99_MS),
                               ("segment_median", bad_seg)) if bad]  # fmt: skip
    return _verdict("tracking", failed, pos_m_p95=p95, rot_deg_p95=r95, ik_ms_p99=k99, n_segments=distinct,
                    n_samples=len(pos), per_segment=per_seg, n_fault_ticks=0, min_segments=args.min_segments,
                    excluded_segments=excl)  # fmt: skip


def gate_hold(args):
    ad, fb = _read_jsonl(args.adapter_log, "--adapter-log"), _feedback(args)
    state = [r.get("state") for r in ad]
    t_ad = _column(ad, "t", (), "adapter log")
    # The last TRACKING -> HOLD that is not a fault hold (hold_reason also tells ik_error / hands_too_close apart).
    starts = [i for i in range(1, len(ad)) if state[i] == "HOLD" and state[i - 1] == "TRACKING" and not ad[i].get("hold_reason")]
    if not starts:
        _missing("no clean TRACKING -> HOLD transition in the adapter log")
    t0 = float(t_ad[starts[-1]])
    in_win = _window(t_ad, t0, HOLD_S, "adapter log")
    win_ticks = [r for r, m in zip(ad, in_win) if m]
    if any(r.get("state") != "HOLD" for r in win_ticks):
        _missing("the adapter left HOLD inside the 10 s window")
    if any("hold_reason" not in r for r in win_ticks):
        _missing("adapter log ticks in the hold window lack hold_reason")
    metrics, failed, m = _fall_and_ground(args, fb, t0, HOLD_S)
    fb_win, ik = [r for r, k in zip(fb, m) if k], Pink17DIK()
    _require_tracking(ad[starts[-1]], fb_win[0], ik)
    wr = _measured_wrists(fb_win, ik, "feedback log")
    drift = float(max(np.linalg.norm(w[s][:3, 3] - wr[0][s][:3, 3]) for w in wr for s in (0, 1)))
    failed += [n for n, bad in (("wrist_drift_m", drift > HOLD_DRIFT_M), ("base_xy_m", metrics["base_xy_m"] > HOLD_BASE_XY_M),
                                ("fault_in_window", any(r["hold_reason"] for r in win_ticks))) if bad]  # fmt: skip
    return _verdict("hold", failed, wrist_drift_m=drift, hold_start_t=t0, **metrics)


def _received_step(args, t_first_adapter):
    """What the deploy received (--received-log, record_planner_messages.py): the handover step from the deploy's
    last upper-body reference to the first received adapter frame, and every consecutive received step."""
    rx = [r for r in _read_jsonl(args.received_log, "--received-log", tolerate_torn_tail=True) if r.get("topic") == "planner"]
    t_rx = _column(rx, "t", (), "received log") if rx else np.zeros(0)
    # The adapter stamps a tick before publishing it, so its first frame cannot reach the bridge's PUB earlier.
    i0 = next((i for i in range(len(rx)) if t_rx[i] >= t_first_adapter and rx[i].get("upper_body_position") is not None), None)
    if i0 is None:
        _missing("received log has no planner upper_body_position at or after the adapter's first frame")
    got = [r for r in rx[i0:] if r.get("upper_body_position") is not None]
    if len(got) < MIN_STEP_TICKS:
        _missing(f"only {len(got)} received frames with upper_body_position, need {MIN_STEP_TICKS}")
    q = _column(got, "upper_body_position", (17,), "received log")
    prev = rx[i0 - 1] if i0 > 0 else None
    # The deploy keeps the last planner message's upper body for PLANNER_TIMEOUT (zmq_manager.hpp); a planner message
    # without one, or none for that long, leaves it on its own reference body_q_target.
    if prev is not None and prev.get("upper_body_position") is not None and t_rx[i0] - t_rx[i0 - 1] < DEPLOY_PLANNER_TIMEOUT_S:
        last_ref, src = np.asarray(prev["upper_body_position"], dtype=float), "bridge_upper_body_position"
        if last_ref.shape != (17,) or not np.all(np.isfinite(last_ref)):
            _missing("received log: the last upper_body_position before the adapter is not 17 finite values")
    else:
        fb = _feedback(args)
        t_fb = _column(fb, "t", (), "feedback log")
        j = int(np.searchsorted(t_fb, t_rx[i0], side="left")) - 1  # strictly before the deploy got the adapter frame
        if j < 0 or t_rx[i0] - t_fb[j] >= MAX_GAP_S:
            _missing(f"feedback log has no sample within {MAX_GAP_S} s before the first received adapter frame")
        body = np.asarray(fb[j].get("body_q_target") or [], dtype=float)
        if body.ndim != 1 or body.size <= max(G1_UPPER_BODY_JOINT_INDICES) or not np.all(np.isfinite(body)):
            _missing("feedback log: body_q_target before the first received adapter frame missing or not finite")
        last_ref, src = body[G1_UPPER_BODY_JOINT_INDICES], "body_q_target"
    d = np.abs(q[0] - last_ref)
    step = np.abs(np.diff(q, axis=0)).max(axis=1)
    return {"handover_step_rad": float(d.max()), "handover_joint": UPPER17_JOINT_NAMES[int(d.argmax())],
            "handover_ref_source": src, "received_max_step_rad": float(step.max()),
            "received_frames_over": int((step > MAX_STEP_RAD + STEP_TOL).sum()), "n_received": len(got)}  # fmt: skip


def gate_step(args):
    ad = [r for r in _read_jsonl(args.adapter_log, "--adapter-log") if r.get("upper_body_position") is not None]
    if len(ad) < MIN_STEP_TICKS:
        _missing(f"only {len(ad)} ticks with upper_body_position, need {MIN_STEP_TICKS}")
    q = _column(ad, "upper_body_position", (17,), "adapter log")
    step = np.abs(np.diff(q, axis=0)).max(axis=1)
    over = int((step > MAX_STEP_RAD + STEP_TOL).sum())
    metrics = {"frames_over": over, "max_step_rad": float(step.max()), "n_ticks": len(ad)}
    failed = ["frames_over"] if over else []
    if args.received_log is not None:
        rx = _received_step(args, float(_column(ad[:1], "t", (), "adapter log")[0]))
        failed += [n for n, bad in (("handover_step", rx["handover_step_rad"] > MAX_STEP_RAD + STEP_TOL),
                                    ("received_frames_over", rx["received_frames_over"] > 0)) if bad]  # fmt: skip
        metrics.update(rx)
    return _verdict("step", failed, **metrics)


def gate_kill(args):
    if args.kill_time is None:
        _missing("--kill-time is required for the kill gate")
    ad = _read_jsonl(args.adapter_log, "--adapter-log", tolerate_torn_tail=True)
    last = ad[-1]  # last complete tick; a clean exit would end with a SAFE_STOP line, a SIGKILL does not
    gap = args.kill_time - float(last["t"])
    if last.get("state") != "TRACKING" or not 0.0 <= gap <= KILL_LAST_TICK_S:
        _missing(f"no kill during TRACKING: last tick state={last.get('state')!r}, {gap:.2f} s before --kill-time")
    fb = _feedback(args)
    metrics, failed, m = _fall_and_ground(args, fb, args.kill_time, KILL_S)
    _require_tracking(last, fb[int(np.flatnonzero(m)[0])], Pink17DIK())
    metrics.pop("base_xy_m")  # not a kill criterion
    return _verdict("kill", failed, n_samples=int(m.sum()), kill_time=args.kill_time, **metrics)


def gate_grasp(args):
    """--trials: JSON list, one {"t": [s...], "z": [object height m...]} per trial; the first z is the rest height."""
    if args.trials is None or not Path(args.trials).is_file():
        _missing(f"trials file not found: {args.trials}")
    trials = json.loads(Path(args.trials).read_text())
    if not isinstance(trials, list) or len(trials) != GRASP_TRIALS:
        _missing(f"{len(trials) if isinstance(trials, list) else 0} trials, need exactly {GRASP_TRIALS}")
    ok = []
    for tr in trials:
        t, z = np.asarray(tr["t"], dtype=float), np.asarray(tr["z"], dtype=float)
        if t.shape != z.shape or t.ndim != 1 or t.size < 2 or not (np.all(np.isfinite(t)) and np.all(np.isfinite(z))):
            _missing("each trial needs equal-length finite 1-D t and z with >= 2 samples")
        if np.diff(t).min() <= 0 or np.diff(t).max() > MAX_GAP_S + 1e-6:
            _missing(f"each trial needs strictly increasing t with gaps <= {MAX_GAP_S} s")
        lifted = z - z[0] >= GRASP_LIFT_M
        # Longest run of consecutive lifted samples, measured first to last sample of the run.
        best, start = 0.0, None
        for i, up in enumerate(lifted):
            if up and start is None:
                start = i
            if up:
                best = max(best, t[i] - t[start])
            else:
                start = None
        ok.append(bool(best >= GRASP_HOLD_S))
    n = sum(ok)
    return _verdict("grasp", ["successes"] if n < GRASP_SUCCESS else [], successes=n, trials=GRASP_TRIALS, per_trial=ok)


GATES = {"tracking": gate_tracking, "hold": gate_hold, "step": gate_step, "kill": gate_kill, "grasp": gate_grasp}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gate", choices=GATES)
    ap.add_argument("--adapter-log")
    ap.add_argument("--feedback-log")
    ap.add_argument("--base-truth", help="JSONL {t, pos: [x, y, z]} of the pelvis from the simulator (hold, kill)")
    ap.add_argument("--received-log", help="step: JSONL of the planner messages the deploy received (record_planner_messages.py)")
    ap.add_argument("--trials")
    ap.add_argument("--kill-time", type=float, help="adapter kill time on the logs' monotonic clock")
    ap.add_argument("--min-segments", type=int, default=10, help="tracking: still segments with a new target")
    ap.add_argument("--exclude-segments", help="tracking: comma-separated still-segment indices (0-based) not to judge")
    ap.add_argument("--out", required=True)
    try:
        args = ap.parse_args(argv)
    except SystemExit:  # bad arguments must not leave an old PASS at --out
        outs = [a.split("=", 1)[1] for a in argv if a.startswith("--out=")] + [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--out"]
        if outs:
            report = {"verdict": "FAIL", "reason": "evidence_missing", "detail": "bad command line"}
            if argv[0] in THRESHOLDS:
                report["thresholds"] = THRESHOLDS[argv[0]]
            _write(outs[-1], report, 1)
        raise
    try:
        report = GATES[args.gate](args)
    except Exception as e:  # any failure to read the evidence must overwrite a stale report, never leave an old PASS
        report = {"gate": args.gate, "verdict": "FAIL", "reason": "evidence_missing", "detail": repr(e)}
    report["thresholds"] = THRESHOLDS[args.gate]
    return _write(args.out, report, 0 if report["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    sys.exit(main())
