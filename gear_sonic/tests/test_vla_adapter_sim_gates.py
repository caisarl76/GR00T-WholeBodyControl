import json
from pathlib import Path

import numpy as np
import pytest

from gear_sonic.scripts.eval_adapter_sim_gates import HOLD_S, KILL_S, main
from gear_sonic.scripts.run_bimanual_vla_adapter import load_primitives
from gear_sonic.utils.teleop.xr_upperbody_bridge import G1_UPPER_BODY_JOINT_INDICES
from gear_sonic.utils.vla_adapter.pink_17d_ik import Pink17DIK
from gear_sonic.utils.vla_adapter.workspace_mapper import load_workspace_config

ROOT = Path(__file__).resolve().parents[2]
CFG_PATH = ROOT / "gear_sonic" / "config" / "vla_adapter" / "agilex_xvla.yaml"
STANDING = np.array([0, 0, 0, 0.2, 0.2, 0.2, -0.2, 0, 0, 0.6, 0.6, 0, 0, 0, 0, 0, 0], dtype=np.float64)
DT = 0.02
_FK = None


def _fk():
    global _FK
    if _FK is None:
        _FK = Pink17DIK().fk_wrists(STANDING)
    return _FK


def body29(waist_yaw=0.0):
    q = np.zeros(29)
    q[G1_UPPER_BODY_JOINT_INDICES] = STANDING
    q[G1_UPPER_BODY_JOINT_INDICES[0]] = waist_yaw
    return q.tolist()


def rotz(deg):
    a = np.radians(deg)
    R = np.eye(4)
    R[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return R


def tick(t, state="TRACKING", wrist=None, q17=None, ik_ms=2.0, hold_reason=None):
    rec = {"t": t, "state": state, "hold_reason": hold_reason, "ik_ms": ik_ms, "gate": "ok", "stop": False}
    if wrist is not None:
        rec["target_wrist"] = {"left": wrist[0].tolist(), "right": wrist[1].tolist()}
    if q17 is not None:
        rec["upper_body_position"] = list(q17)
    return rec


def quat(tilt):
    """Unit quaternion (w, x, y, z): rotation by `tilt` rad about the world x axis."""
    return [float(np.cos(tilt / 2)), float(np.sin(tilt / 2)), 0.0, 0.0]


def noise(t, scale=1e-4):
    """Deterministic small sensor noise, so PASS tests do not run on frozen data."""
    return scale * np.sin(1000.0 * t)


def fb_stream(ts, waist=None, tilt=lambda t: 0.01 * np.sin(t), const_quat=False, quat_norm=1.0, drop=None):
    """Feedback records. base_trans_measured is the deploy's fixed default: the gates must ignore it."""
    out = []
    for t in ts:
        q = quat(0.0 if const_quat else tilt(t) + noise(t))
        fb = {
            "t": float(t),
            "body_q_measured": body29(0.0 if waist is None else waist(t)),
            "base_quat_measured": [x * quat_norm for x in q],
            "base_trans_measured": [0.0, -1.0, 0.793],
        }
        fb.pop(drop, None)
        out.append(fb)
    return out


def truth_stream(ts, z=lambda t: 0.79, x=lambda t: 0.0):
    return [{"t": float(t), "pos": [x(t) + noise(t), noise(t + 1), z(t) + noise(t + 2)]} for t in ts]


def synth(pos_err=0.0, rot_err_deg=0.0, ik_ms=2.0, ik_spike=False, drop_field=None, moving_s=1.0, still_s=1.2,
          n_seg=12, seg_errs=None, fault_at=None, drop_tick_field=None):
    """Target moves for moving_s, then n_seg still segments of still_s each, each with a new target.
    During a segment the measured wrists differ from the target by seg_errs[k] m (pos_err by default)
    and rot_err_deg; the offset direction turns by 150 deg per segment so consecutive targets differ."""
    base = _fk()
    seg_errs = seg_errs or [pos_err] * n_seg
    n_move, n_still = round(moving_s / DT), round(still_s / DT)
    adapter, ts = [], []
    for i in range(n_move + n_still * len(seg_errs)):
        t = 100.0 + i * DT
        if i < n_move:
            wrist = [T.copy() for T in base]
            for T in wrist:
                T[:3, 3] += [0.2 * (i + 1) / n_move, 0, 0]
        else:
            k = (i - n_move) // n_still
            th = np.radians(150 * k)
            wrist = []
            for T in base:
                T = T.copy()
                T[:3, 3] += seg_errs[k] * np.array([np.cos(th), np.sin(th), 0])
                wrist.append(T @ rotz(rot_err_deg))
        rec = tick(t, wrist=wrist, ik_ms=50.0 if ik_spike and i % 20 == 0 else ik_ms,  # 5 % slow ticks
                   hold_reason="reach" if fault_at == i else None)
        rec.pop(drop_tick_field, None)
        adapter.append(rec)
        ts.append(t)
    return {"adapter": adapter, "feedback": fb_stream(ts, drop=drop_field), "extra": []}


def synth_hold(duration_s, drop_field=None, waist_drift=0.0, base_xy=0.0, z0=0.79, z_drop=False, fault=False,
               restart=False, fault_in_window=False, fb_s=None, fb_dt=DT, tilt_end=None, const_quat=False, truth=True):
    """1 s TRACKING, then HOLD for duration_s. Optional drift during the hold."""
    wrist = _fk()
    n_track, n_hold = 50, round(duration_s / DT)
    t0 = 100.0 + n_track * DT
    adapter = []
    for i in range(n_track + n_hold):
        state = "HOLD" if i >= n_track else "TRACKING"
        if restart and i == n_track + 50:
            state = "RAMP_TO_TRACK"
        reason = "reach" if (fault and i == n_track) or (fault_in_window and i == n_track + 100) else None
        adapter.append(tick(100.0 + i * DT, state=state, wrist=wrist, hold_reason=reason))
    end = t0 + (fb_s if fb_s is not None else duration_s)
    ts = np.arange(100.0, end, fb_dt)
    k = lambda t: min(max((t - t0) / HOLD_S, 0.0), 1.0)  # 0 -> 1 during the hold window
    tilt = (lambda t: 0.01 * np.sin(t) if tilt_end is None else tilt_end * k(t))
    fb = fb_stream(ts, waist=lambda t: waist_drift * k(t), tilt=tilt, const_quat=const_quat, drop=drop_field)
    tr = truth_stream(ts, z=lambda t: z0 * (0.5 if z_drop and k(t) > 0.5 else 1.0), x=lambda t: base_xy * k(t))
    return {"adapter": adapter, "feedback": fb, "truth": tr if truth else None, "extra": []}


def synth_step(step, n=200, drop_field=None):
    adapter = []
    for i in range(n):
        q = STANDING.copy()
        q[3] += 0.01 * i if i < n // 2 else 0.01 * (n // 2) + step * (i - n // 2)
        rec = tick(100.0 + i * DT, state="HOLD", q17=q)
        rec.pop(drop_field, None)
        adapter.append(rec)
    return {"adapter": adapter, "feedback": None, "extra": []}


def synth_kill(after_s=6.0, kill_time=110.0, last_state="TRACKING", clean_exit=False, torn=False, stale_s=0.02,
               tilt_end=None, const_quat=False, z_drop=False, z0=0.79, truth=True, drop_field=None, fb_dt=DT):
    """Adapter log ends `stale_s` before kill_time (a SIGKILL leaves no SAFE_STOP line); feedback runs on."""
    wrist = _fk()
    adapter = [tick(t, state=last_state, wrist=wrist) for t in np.arange(kill_time - 3.0, kill_time - stale_s + 1e-9, DT)]
    if clean_exit:
        adapter.append({"t": kill_time - 0.01, "state": "SAFE_STOP", "stop": True})
    ts = np.arange(kill_time - 5.0, kill_time + after_s, fb_dt)
    tilt = (lambda t: 0.01 * np.sin(t) if tilt_end is None else tilt_end * min(max((t - kill_time) / KILL_S, 0.0), 1.0))
    fb = fb_stream(ts, tilt=tilt, const_quat=const_quat, drop=drop_field)
    tr = truth_stream(ts, z=lambda t: z0 * (0.5 if z_drop and t > kill_time + 2.0 else 1.0))
    return {"adapter": adapter, "feedback": fb, "truth": tr if truth else None, "tail": '{"t": 109.9, "sta' if torn else "",
            "extra": ["--kill-time", str(kill_time)]}  # fmt: skip


def _jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def run_gate(tmp_path, gate, data, out=None):
    out = Path(out or tmp_path / "r.json")
    args = [gate, "--out", str(out)] + data["extra"]
    if data["adapter"] is not None:
        args += ["--adapter-log", str(_jsonl(tmp_path / "a.jsonl", data["adapter"]))]
        if data.get("tail"):
            with open(tmp_path / "a.jsonl", "a") as f:
                f.write(data["tail"])
    if data["feedback"] is not None:
        args += ["--feedback-log", str(_jsonl(tmp_path / "f.jsonl", data["feedback"]))]
    if data.get("truth") is not None:
        args += ["--base-truth", str(_jsonl(tmp_path / "b.jsonl", data["truth"]))]
    rc = main(args)
    r = json.loads(out.read_text())
    assert rc == (0 if r["verdict"] == "PASS" else 1)
    return r


def assert_missing(r):
    assert r["verdict"] == "FAIL" and r["reason"] == "evidence_missing", r


# ---- tracking ----


def test_tracking_gate_thresholds(tmp_path):
    assert run_gate(tmp_path, "tracking", synth(pos_err=0.020, rot_err_deg=5, ik_ms=2))["verdict"] == "PASS"
    assert run_gate(tmp_path, "tracking", synth(pos_err=0.030, rot_err_deg=5, ik_ms=2))["verdict"] == "FAIL"


def test_tracking_gate_rotation_fails(tmp_path):
    r = run_gate(tmp_path, "tracking", synth(pos_err=0.010, rot_err_deg=15))
    assert r["verdict"] == "FAIL" and "rot_p95" in r["failed"]


def test_tracking_gate_ik_time_fails(tmp_path):
    r = run_gate(tmp_path, "tracking", synth(pos_err=0.010, rot_err_deg=5, ik_spike=True))
    assert r["verdict"] == "FAIL" and r["failed"] == ["ik_ms_p99"]


def test_tracking_gate_ignores_moving_target(tmp_path):
    # While the target moves, the measured wrist is 20 cm away; that must not count.
    r = run_gate(tmp_path, "tracking", synth(pos_err=0.010, rot_err_deg=5, moving_s=3.0))
    assert r["verdict"] == "PASS" and r["pos_m_p95"] < 0.025


def test_tracking_gate_two_bad_segments_fail(tmp_path):
    # 13 good targets + 2 fully bad ones: each target weighs the same, so this must fail.
    r = run_gate(tmp_path, "tracking", synth(rot_err_deg=5, seg_errs=[0.010] * 6 + [0.05] + [0.010] * 7 + [0.05]))
    assert r["verdict"] == "FAIL" and "segment_median" in r["failed"]


def test_tracking_gate_excluded_segments_are_not_judged(tmp_path):
    # Unreachable targets (e.g. a hand inside the thigh) can be left out by index; the report says which ones.
    data = synth(rot_err_deg=5, seg_errs=[0.010] * 6 + [0.05] + [0.010] * 7 + [0.05])
    data["extra"] += ["--exclude-segments", "6,14"]
    r = run_gate(tmp_path, "tracking", data)
    assert r["verdict"] == "PASS" and r["excluded_segments"] == [6, 14], r
    assert [s["idx"] for s in r["per_segment"]] == [i for i in range(15) if i not in (6, 14)]


def test_tracking_gate_exclude_unknown_segment_is_evidence_missing(tmp_path):
    data = synth(pos_err=0.010, rot_err_deg=5)
    data["extra"] += ["--exclude-segments", "99"]
    assert_missing(run_gate(tmp_path, "tracking", data))


def test_tracking_gate_one_bad_segment_fails_even_if_pooled_p95_ok(tmp_path):
    r = run_gate(tmp_path, "tracking", synth(rot_err_deg=5, seg_errs=[0.010] * 11 + [0.05]))
    assert r["verdict"] == "FAIL" and "segment_median" in r["failed"]


def test_tracking_gate_unjudged_segments_are_evidence_missing(tmp_path):
    # 13 good + 2 bad targets, but the feedback of the 2 bad segments is missing: must not pass silently.
    data = synth(rot_err_deg=5, seg_errs=[0.010] * 6 + [0.05] + [0.010] * 7 + [0.05])
    n_move, n_still = 50, 60
    bad = [(n_move + 6 * n_still, n_move + 7 * n_still), (n_move + 14 * n_still, n_move + 15 * n_still)]
    data["feedback"] = [r for i, r in enumerate(data["feedback"]) if not any(a <= i < b for a, b in bad)]
    assert_missing(run_gate(tmp_path, "tracking", data))


def test_tracking_gate_fault_on_tick_without_target_fails(tmp_path):
    data = synth(pos_err=0.010)
    data["adapter"].append({"t": 999.0, "state": "SAFE_STOP", "hold_reason": "ik_error", "stop": True})
    assert run_gate(tmp_path, "tracking", data)["reason"] == "fault_hold_in_run"


def test_tracking_gate_fault_hold_fails(tmp_path):
    r = run_gate(tmp_path, "tracking", synth(pos_err=0.010, fault_at=300))
    assert r["verdict"] == "FAIL" and r["reason"] == "fault_hold_in_run" and r["first_reason"] == "reach" and r["n_fault_ticks"] == 1


def test_tracking_gate_too_few_new_targets_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "tracking", synth(pos_err=0.010, n_seg=5)))


def test_tracking_gate_never_moved_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "tracking", synth(pos_err=0.010, n_seg=1, still_s=20.0)))


def test_tracking_gate_no_still_segment_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "tracking", synth(moving_s=5.0, still_s=0.4, n_seg=1)))


@pytest.mark.parametrize("field", ["target_wrist", "ik_ms", "hold_reason"])
def test_tracking_gate_missing_tick_field_is_evidence_missing(tmp_path, field):
    assert_missing(run_gate(tmp_path, "tracking", synth(pos_err=0.010, drop_tick_field=field)))


def test_tracking_gate_missing_body_q_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "tracking", synth(drop_field="body_q_measured")))


# ---- hold ----


def test_hold_gate_passes_when_still(tmp_path):
    assert run_gate(tmp_path, "hold", synth_hold(duration_s=12.0))["verdict"] == "PASS"


def test_hold_gate_needs_ten_seconds(tmp_path):
    assert_missing(run_gate(tmp_path, "hold", synth_hold(duration_s=4.0)))


def test_hold_gate_short_feedback_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "hold", synth_hold(duration_s=12.0, fb_s=9.6)))


def test_hold_gate_sparse_feedback_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "hold", synth_hold(duration_s=12.0, fb_dt=0.5)))


def test_hold_gate_without_base_truth_is_evidence_missing(tmp_path):
    # base_trans_measured is a constant in the stream and must never stand in for ground truth.
    assert_missing(run_gate(tmp_path, "hold", synth_hold(duration_s=12.0, truth=False)))


def test_hold_gate_constant_quaternion_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "hold", synth_hold(duration_s=12.0, const_quat=True)))


def test_hold_gate_frozen_base_truth_is_evidence_missing(tmp_path):
    data = synth_hold(duration_s=12.0)
    data["truth"] = [{"t": r["t"], "pos": [0.0, 0.0, 0.79]} for r in data["truth"]]
    assert_missing(run_gate(tmp_path, "hold", data))


def test_kill_gate_frozen_base_truth_is_evidence_missing(tmp_path):
    data = synth_kill()
    data["truth"] = [{"t": r["t"], "pos": [0.0, 0.0, 0.79]} for r in data["truth"]]
    assert_missing(run_gate(tmp_path, "kill", data))


def test_hold_gate_quaternion_frozen_except_one_sample_is_evidence_missing(tmp_path):
    data = synth_hold(duration_s=12.0, const_quat=True)
    data["feedback"][len(data["feedback"]) // 2]["base_quat_measured"] = quat(1e-12)
    assert_missing(run_gate(tmp_path, "hold", data))


def test_hold_gate_missing_quaternion_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "hold", synth_hold(duration_s=12.0, drop_field="base_quat_measured")))


def test_hold_gate_wrist_drift_fails(tmp_path):
    r = run_gate(tmp_path, "hold", synth_hold(duration_s=12.0, waist_drift=0.2))
    assert r["verdict"] == "FAIL" and r["failed"] == ["wrist_drift_m"] and r["wrist_drift_m"] > 0.01


def test_hold_gate_base_slide_fails(tmp_path):
    r = run_gate(tmp_path, "hold", synth_hold(duration_s=12.0, base_xy=0.05))
    assert r["verdict"] == "FAIL" and r["failed"] == ["base_xy_m"]


def test_hold_gate_height_drop_fails(tmp_path):
    r = run_gate(tmp_path, "hold", synth_hold(duration_s=12.0, z_drop=True))
    assert r["verdict"] == "FAIL" and r["failed"] == ["low_z_frames"] and r["low_z_frames"] > 0


def test_hold_gate_tilt_is_a_fall(tmp_path):
    r = run_gate(tmp_path, "hold", synth_hold(duration_s=12.0, tilt_end=0.8))
    assert r["verdict"] == "FAIL" and r["failed"] == ["fall_tilt"] and r["max_tilt_rad"] > 0.5


def test_hold_gate_already_lying_down_fails(tmp_path):
    r = run_gate(tmp_path, "hold", synth_hold(duration_s=12.0, z0=0.2))
    assert r["verdict"] == "FAIL" and r["failed"] == ["not_standing_at_start"]


def test_hold_gate_non_unit_quaternion_is_evidence_missing(tmp_path):
    data = synth_hold(duration_s=12.0)
    for r in data["feedback"]:
        r["base_quat_measured"] = [2 * x for x in r["base_quat_measured"]]
    assert_missing(run_gate(tmp_path, "hold", data))


def test_hold_gate_fault_in_window_fails(tmp_path):
    r = run_gate(tmp_path, "hold", synth_hold(duration_s=12.0, fault_in_window=True))
    assert r["verdict"] == "FAIL" and r["failed"] == ["fault_in_window"]


def test_hold_gate_ignores_fault_hold_and_needs_a_clean_one(tmp_path):
    # The only TRACKING -> HOLD transition is a fault hold (hold_reason set): no clean hold to judge.
    assert_missing(run_gate(tmp_path, "hold", synth_hold(duration_s=12.0, fault=True)))


def test_hold_gate_window_must_stay_in_hold(tmp_path):
    assert_missing(run_gate(tmp_path, "hold", synth_hold(duration_s=12.0, restart=True)))


# ---- step ----


def test_step_gate(tmp_path):
    assert run_gate(tmp_path, "step", synth_step(step=0.05))["verdict"] == "PASS"
    r = run_gate(tmp_path, "step", synth_step(step=0.06))
    assert r["verdict"] == "FAIL" and r["frames_over"] > 0 and r["max_step_rad"] > 0.05


def test_step_gate_missing_field_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "step", synth_step(step=0.01, drop_field="upper_body_position")))


def test_step_gate_too_few_ticks_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "step", synth_step(step=0.01, n=10)))


def synth_received(tmp_path, ramp, n=120, last_bridge_age_s=38.0, with_target=True):
    """Adapter frames all at A; the deploy's reference before them is REF (0.27 rad away on one wrist roll).
    The bridge forwards A either at once (ramp=False, the A/B 1 handover) or step-limited from REF (ramp=True)."""
    a = STANDING.copy()
    ref = a.copy()
    ref[6] -= 0.27
    adapter = [tick(100.0 + i * DT, state="HOLD", q17=a) for i in range(n)]
    body = np.zeros(29)
    body[G1_UPPER_BODY_JOINT_INDICES] = ref
    fb = [{"t": 95.0 + i * DT, **({"body_q_target": body.tolist()} if with_target else {})} for i in range(int(10 / DT))]
    rx = [{"t": 100.0 - last_bridge_age_s, "topic": "planner", "mode": [0], "upper_body_position": ref.tolist()},
          {"t": 100.0 - last_bridge_age_s + 0.001, "topic": "manager_state"}]  # fmt: skip
    for i in range(3, n):  # the bridge missed the adapter's first 3 frames (ZMQ slow joiner)
        q = ref + np.clip(a - ref, -0.05 * (i - 2), 0.05 * (i - 2)) if ramp else a
        rx.append({"t": 100.0 + i * DT + 0.002, "topic": "planner", "mode": [0], "upper_body_position": q.tolist()})
    data = synth_step(step=0.0, n=n)
    data["adapter"], data["feedback"] = adapter, fb
    data["extra"] = ["--received-log", str(_jsonl(tmp_path / "rx.jsonl", rx))]
    return data


def test_step_gate_received_handover_jump_fails(tmp_path):
    r = run_gate(tmp_path, "step", synth_received(tmp_path, ramp=False))
    assert r["verdict"] == "FAIL" and r["failed"] == ["handover_step"], r
    assert r["handover_step_rad"] == pytest.approx(0.27, abs=1e-6) and r["handover_ref_source"] == "body_q_target"
    assert r["max_step_rad"] == 0.0 and r["received_max_step_rad"] == 0.0  # the old check alone would pass


def test_step_gate_received_ramp_passes(tmp_path):
    r = run_gate(tmp_path, "step", synth_received(tmp_path, ramp=True))
    assert r["verdict"] == "PASS", r
    assert r["handover_step_rad"] == pytest.approx(0.05, abs=1e-6) and r["received_max_step_rad"] <= 0.05 + 1e-6


def test_step_gate_received_uses_a_recent_bridge_upper_body_as_the_last_reference(tmp_path):
    # A bridge upper_body_position 0.5 s before the adapter is what the deploy still tracks (timeout 1 s).
    r = run_gate(tmp_path, "step", synth_received(tmp_path, ramp=False, last_bridge_age_s=0.5))
    assert r["handover_ref_source"] == "bridge_upper_body_position" and r["verdict"] == "FAIL"


def test_step_gate_received_consecutive_jump_fails(tmp_path):
    data = synth_received(tmp_path, ramp=True)
    rx = [json.loads(line) for line in (tmp_path / "rx.jsonl").read_text().splitlines()]
    rx[60]["upper_body_position"][2] += 0.2
    _jsonl(tmp_path / "rx.jsonl", rx)
    r = run_gate(tmp_path, "step", data)
    assert r["verdict"] == "FAIL" and "received_frames_over" in r["failed"] and r["received_frames_over"] == 2


def test_step_gate_received_log_missing_is_evidence_missing(tmp_path):
    data = synth_received(tmp_path, ramp=True)
    data["extra"] = ["--received-log", str(tmp_path / "nope.jsonl")]
    assert_missing(run_gate(tmp_path, "step", data))


def test_step_gate_received_without_body_q_target_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "step", synth_received(tmp_path, ramp=True, with_target=False)))


def test_record_planner_messages_writes_the_fields_the_gate_reads():
    from gear_sonic.scripts.record_planner_messages import record_one
    from gear_sonic.utils.teleop.xr_upperbody_bridge import (
        build_heading_hold_planner_message,
        build_manager_state_message,
        build_start_control_messages,
    )

    q = np.linspace(-0.1, 0.1, 17)
    p = record_one(build_heading_hold_planner_message(0.0, upper_body_position=q), 5.0)
    assert p["t"] == 5.0 and p["topic"] == "planner" and np.allclose(p["upper_body_position"], q, atol=1e-6)
    assert "upper_body_position" not in record_one(build_heading_hold_planner_message(0.0), 5.0)
    c = record_one(build_start_control_messages(heading_yaw=None, upper_body_position=None)[-1], 6.0)
    assert c["topic"] == "command" and c["start"] == [1] and c["stop"] == [0]
    assert record_one(build_manager_state_message(stream_mode=5), 7.0)["topic"] == "manager_state"
    assert record_one(b"other", 8.0) == {"t": 8.0, "topic": "unknown"}


def test_step_gate_without_received_log_keeps_the_old_report(tmp_path):
    r = run_gate(tmp_path, "step", synth_step(step=0.05))
    assert r["verdict"] == "PASS" and "handover_step_rad" not in r


# ---- kill ----


def test_kill_gate_passes_after_a_real_kill(tmp_path):
    assert run_gate(tmp_path, "kill", synth_kill())["verdict"] == "PASS"


def test_kill_gate_tolerates_one_torn_last_line(tmp_path):
    assert run_gate(tmp_path, "kill", synth_kill(torn=True))["verdict"] == "PASS"


def test_kill_gate_height_drop_fails(tmp_path):
    r = run_gate(tmp_path, "kill", synth_kill(z_drop=True))
    assert r["verdict"] == "FAIL" and r["failed"] == ["low_z_frames"]


def test_kill_gate_tilt_is_a_fall(tmp_path):
    r = run_gate(tmp_path, "kill", synth_kill(tilt_end=0.8))
    assert r["verdict"] == "FAIL" and r["failed"] == ["fall_tilt"]


def test_kill_gate_already_lying_down_fails(tmp_path):
    r = run_gate(tmp_path, "kill", synth_kill(z0=0.2))
    assert r["verdict"] == "FAIL" and r["failed"] == ["not_standing_at_start"]


def test_kill_gate_clean_exit_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "kill", synth_kill(clean_exit=True)))


def test_kill_gate_idle_hold_at_kill_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "kill", synth_kill(last_state="HOLD")))


def test_kill_gate_adapter_stopped_long_before_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "kill", synth_kill(stale_s=1.0)))


def test_kill_gate_without_adapter_log_is_evidence_missing(tmp_path):
    data = synth_kill()
    data["adapter"] = None
    assert_missing(run_gate(tmp_path, "kill", data))


def test_kill_gate_without_base_truth_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "kill", synth_kill(truth=False)))


def test_kill_gate_constant_quaternion_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "kill", synth_kill(const_quat=True)))


def test_kill_gate_short_recording_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "kill", synth_kill(after_s=1.0)))


def test_kill_gate_sparse_feedback_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "kill", synth_kill(fb_dt=0.5)))


def test_kill_gate_missing_quaternion_is_evidence_missing(tmp_path):
    assert_missing(run_gate(tmp_path, "kill", synth_kill(drop_field="base_quat_measured")))


def test_kill_gate_needs_kill_time(tmp_path):
    data = synth_kill()
    data["extra"] = []
    assert_missing(run_gate(tmp_path, "kill", data))


# ---- grasp ----


def run_grasp(tmp_path, successes, trials, lift=0.08, hold_s=4.0):
    t = np.arange(0, 8.0, 0.1)
    out = []
    for k in range(trials):
        z = np.full_like(t, 0.80)
        if k < successes:
            z[(t >= 2.0) & (t < 2.0 + hold_s)] += lift
        out.append({"t": t.tolist(), "z": z.tolist()})
    (tmp_path / "trials.json").write_text(json.dumps(out))
    rc = main(["grasp", "--trials", str(tmp_path / "trials.json"), "--out", str(tmp_path / "g.json")])
    r = json.loads((tmp_path / "g.json").read_text())
    assert rc == (0 if r["verdict"] == "PASS" else 1)
    return r


def test_grasp_gate_counts(tmp_path):
    assert run_grasp(tmp_path, successes=8, trials=10)["verdict"] == "PASS"
    assert run_grasp(tmp_path, successes=7, trials=10)["verdict"] == "FAIL"
    assert run_grasp(tmp_path, successes=8, trials=8)["reason"] == "evidence_missing"


def test_grasp_gate_needs_five_cm_and_three_seconds(tmp_path):
    assert run_grasp(tmp_path, successes=10, trials=10, lift=0.04)["verdict"] == "FAIL"
    assert run_grasp(tmp_path, successes=10, trials=10, hold_s=2.0)["verdict"] == "FAIL"


def test_grasp_gate_needs_exactly_ten_trials(tmp_path):
    assert_missing(run_grasp(tmp_path, successes=10, trials=11))


def test_grasp_gate_gap_or_disorder_is_evidence_missing(tmp_path):
    for t in ([0, 1, 2], [0, 0.1, 0.1], [0, 0.1, 0.05]):
        (tmp_path / "trials.json").write_text(json.dumps([{"t": t, "z": [0.8] * 3}] * 10))
        assert main(["grasp", "--trials", str(tmp_path / "trials.json"), "--out", str(tmp_path / "g.json")]) == 1
        assert_missing(json.loads((tmp_path / "g.json").read_text()))


def test_grasp_gate_bad_trial_is_evidence_missing(tmp_path):
    (tmp_path / "trials.json").write_text(json.dumps([{"t": [0, 1], "z": [0.8]}] * 10))
    assert main(["grasp", "--trials", str(tmp_path / "trials.json"), "--out", str(tmp_path / "g.json")]) == 1
    assert_missing(json.loads((tmp_path / "g.json").read_text()))


# ---- evidence rule ----


def test_missing_log_file_is_evidence_missing(tmp_path):
    rc = main(["step", "--adapter-log", str(tmp_path / "none.jsonl"), "--out", str(tmp_path / "r.json")])
    assert rc == 1
    assert_missing(json.loads((tmp_path / "r.json").read_text()))


@pytest.mark.parametrize("gate", ["tracking", "hold", "step", "kill"])
def test_missing_inputs_option_is_evidence_missing(tmp_path, gate):
    assert main([gate, "--out", str(tmp_path / "r.json")]) == 1
    assert_missing(json.loads((tmp_path / "r.json").read_text()))


def test_bad_command_line_overwrites_previous_pass_report(tmp_path):
    out = tmp_path / "r.json"
    assert run_gate(tmp_path, "step", synth_step(step=0.01), out=out)["verdict"] == "PASS"
    with pytest.raises(SystemExit):
        main(["step", "--bogus", "--out", str(out)])
    assert_missing(json.loads(out.read_text()))


@pytest.mark.parametrize("content", ["", "not json\n", '{"t": 1}\n[1, 2]\n'])
def test_corrupt_log_overwrites_previous_pass_report(tmp_path, content):
    out = tmp_path / "r.json"
    assert run_gate(tmp_path, "step", synth_step(step=0.01), out=out)["verdict"] == "PASS"
    (tmp_path / "a.jsonl").write_text(content)
    assert main(["step", "--adapter-log", str(tmp_path / "a.jsonl"), "--out", str(out)]) == 1
    assert_missing(json.loads(out.read_text()))


def test_corrupt_feedback_overwrites_previous_pass_report(tmp_path):
    out = tmp_path / "r.json"
    assert run_gate(tmp_path, "kill", synth_kill(), out=out)["verdict"] == "PASS"
    (tmp_path / "f.jsonl").write_text('{"t": 1, "base_quat_measured": "oops"}\n')
    assert main(["kill", "--adapter-log", str(tmp_path / "a.jsonl"), "--feedback-log", str(tmp_path / "f.jsonl"),
                 "--base-truth", str(tmp_path / "b.jsonl"), "--kill-time", "110", "--out", str(out)]) == 1
    assert_missing(json.loads(out.read_text()))


# ---- artifacts ----


@pytest.mark.parametrize("name", ["primitives_tracking.jsonl", "primitives_grasp.jsonl"])
def test_primitive_files_load(name):
    cfg = load_workspace_config(CFG_PATH)
    assert load_primitives(cfg, ROOT / "docs" / "artifacts" / "vla-adapter-phase1" / name)


# ---- final fix wave ----


def _far_target(data):
    """The adapter targets are 0.2 m from where the (standing) robot is: it was never under adapter control."""
    for r in data["adapter"]:
        if "target_wrist" in r:
            r["target_wrist"]["left"][0][3] += 0.2
    return data


def test_hold_gate_robot_not_tracking_the_adapter_is_evidence_missing(tmp_path):
    r = run_gate(tmp_path, "hold", _far_target(synth_hold(duration_s=12.0)))
    assert_missing(r)
    assert "not tracking the adapter" in r["detail"]


def test_kill_gate_robot_not_tracking_the_adapter_is_evidence_missing(tmp_path):
    r = run_gate(tmp_path, "kill", _far_target(synth_kill()))
    assert_missing(r)
    assert "not tracking the adapter" in r["detail"]


def test_hold_and_kill_gates_accept_a_small_tracking_error_at_the_window_start(tmp_path):
    for gate, data in (("hold", synth_hold(duration_s=12.0)), ("kill", synth_kill())):
        for r in data["adapter"]:
            r["target_wrist"]["left"][0][3] += 0.04
        assert run_gate(tmp_path, gate, data)["verdict"] == "PASS"


def test_thresholds_are_in_every_report(tmp_path):
    ok = run_gate(tmp_path, "tracking", synth(pos_err=0.010, rot_err_deg=5))
    assert ok["verdict"] == "PASS" and ok["thresholds"]["pos_p95_m"] == 0.025
    reports = [
        run_gate(tmp_path, "tracking", synth(pos_err=0.030, rot_err_deg=5)),  # FAIL
        run_gate(tmp_path, "tracking", synth(pos_err=0.010, fault_at=300)),  # fault_hold_in_run
        run_gate(tmp_path, "tracking", synth(pos_err=0.010, n_seg=5)),  # evidence_missing
    ]
    assert [r.get("reason") for r in reports] == [None, "fault_hold_in_run", "evidence_missing"]
    assert all(r["verdict"] == "FAIL" and r["thresholds"] == ok["thresholds"] for r in reports)
    for gate, key in (("hold", "wrist_drift_m"), ("step", "max_step_rad"), ("kill", "kill_s"), ("grasp", "lift_m")):
        assert main([gate, "--out", str(tmp_path / "m.json")]) == 1
        r = json.loads((tmp_path / "m.json").read_text())
        assert_missing(r)
        assert key in r["thresholds"]


def test_tracking_gate_feedback_gap_in_a_still_segment_is_evidence_missing(tmp_path):
    # Segment 3 keeps 20 of its 26 judged feedback samples, but 6 in a row are lost: a 0.14 s gap.
    data = synth(pos_err=0.010, rot_err_deg=5)
    start = 50 + 3 * 60 + 25  # first judged sample of segment 3 (STILL_S after its start)
    data["feedback"] = [r for i, r in enumerate(data["feedback"]) if not start + 9 <= i < start + 15]
    r = run_gate(tmp_path, "tracking", data)
    assert_missing(r)
    assert "still segment" in r["detail"] and "20 feedback samples" in r["detail"]
