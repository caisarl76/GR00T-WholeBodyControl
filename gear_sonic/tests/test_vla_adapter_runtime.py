import io
import json
from pathlib import Path

import numpy as np
import pytest

import gear_sonic.scripts.run_bimanual_vla_adapter as adapter
from gear_sonic.scripts.run_bimanual_vla_adapter import (
    MAX_JOINT_STEP,
    AdapterCore,
    PrimitiveFeeder,
    load_primitives,
    load_replay,
    main,
    primitive_chunk,
    run_loop,
)
from gear_sonic.utils.teleop.xr_upperbody_bridge import (
    G1_STANDING_UPPER_BODY,
    G1_UPPER_BODY_JOINT_INDICES,
    BridgeConfig,
    frame_from_mapping,
)
from gear_sonic.utils.vla_adapter.canonical_types import CanonicalBimanualChunk, se3_to_arm_target
from gear_sonic.utils.vla_adapter.decoders.r2si_primitives import grip, shift_ee
from gear_sonic.utils.vla_adapter.dex3_pinch_mapper import DEX3_PINCH
from gear_sonic.utils.vla_adapter.pink_17d_ik import Pink17DIK
from gear_sonic.utils.vla_adapter.reverse_state_mapper import g1_state_to_source_ee20
from gear_sonic.utils.vla_adapter.workspace_mapper import g1_wrist_to_source_tcp, load_workspace_config

CFG_PATH = Path(__file__).resolve().parents[1] / "config" / "vla_adapter" / "agilex_xvla.yaml"
CFG = load_workspace_config(CFG_PATH)
STANDING = np.asarray(G1_STANDING_UPPER_BODY, dtype=float)
IK = Pink17DIK()  # shared by the extra tests; every AdapterCore re-seeds it on its first feedback
# Inside the joint limits, palms 0.068 m apart (closer than the 0.08 m gate).
PALMS_CLOSE = np.array(
    [0.0, 0.0, 0.332, -0.281, -0.281, 0.19, -0.19, -1.38, 1.38, 0.5, 0.5, -0.788, 0.788, -0.287, -0.287, 1.174, -1.174]
)


def fb(upper17=STANDING, lh=None, rh=None):
    body = np.zeros(29)
    body[G1_UPPER_BODY_JOINT_INDICES] = upper17
    return {
        "body_q_measured": body.tolist(),
        "left_hand_q": (lh if lh is not None else np.zeros(7)).tolist(),
        "right_hand_q": (rh if rh is not None else np.zeros(7)).tolist(),
    }


def follow(core):
    """Feedback of a robot that is exactly where the adapter last sent it (standing before the seed)."""
    return fb(core._sent if core.seeded else STANDING)


def run(core, seconds, t0=0.0, feedback=follow):
    out, t = [], t0
    while t < t0 + seconds:
        out.append(core.tick(t, follow(core) if feedback is follow else feedback() if feedback else None))
        t += 0.02
    return out


def stop_run(frames):
    """Indices of the stop frames; asserts they are consecutive and that no other frame follows them."""
    stops = [k for k, f in enumerate(frames) if f is not None and f["stop"]]
    assert stops == list(range(stops[0], stops[0] + len(stops)))
    assert all(f is None for f in frames[stops[-1] + 1 :])
    return stops


# ---- tests from the brief ----


def test_no_output_before_feedback():
    assert AdapterCore(CFG).tick(0.0, None) is None


def test_hold_frames_are_valid_bridge_frames_and_equal_measured_pose():
    frames = run(AdapterCore(CFG), 1.0)
    assert all(f is not None for f in frames)
    f = frame_from_mapping(frames[-1])  # the format the bridge accepts
    np.testing.assert_allclose(f.upper_body_position, STANDING, atol=0.01)
    assert f.mode == 0 and not f.stop
    assert f.movement == (0.0, 0.0, 0.0) and f.speed == 0.0
    assert f.velocity_provided and not np.any(f.upper_body_velocity)
    json.dumps(frames[-1])  # must be plain JSON


def test_joint_step_never_exceeds_filter_limit_during_primitive():
    core = AdapterCore(CFG)
    run(core, 0.1)
    core.push_chunk(shift_ee(core.current_target, "left", np.array([0.10, 0, 0.05]), now=0.1), now=0.1)
    frames = [f for f in run(core, 3.0, t0=0.1)]
    q = np.array([f["upper_body_position"] for f in frames])
    assert np.max(np.abs(np.diff(q, axis=0))) <= 0.05 + 1e-6
    assert core.last_log["state"] == "HOLD" and core.last_log["e_pos_sent"]["left"] < 0.01


def test_joint_step_is_clipped_when_the_target_jumps():
    # A 3-step chunk to a pose 0.6 m away: the IK output jumps by about 0.3 rad per frame.
    core = AdapterCore(CFG, ik=IK)
    frames = run(core, 0.1)
    far = core.current_target.left.copy()
    far[0, 3] += 0.6
    arm, still = se3_to_arm_target(far, 0.0), se3_to_arm_target(core.current_target.right, 0.0)
    assert core.push_chunk(CanonicalBimanualChunk(0.1, 0.02, "g1_pelvis", [arm] * 3, [still] * 3), now=0.1)
    frames = frames[-1:] + run(core, 2.0, t0=0.1)  # includes the step from the last warm-up frame
    steps = np.abs(np.diff(np.array([f["upper_body_position"] for f in frames]), axis=0))
    assert np.max(steps) <= 0.05 + 1e-6
    assert np.max(steps) > 0.049  # the limiter was the binding limit


def test_unreachable_target_ends_in_hold_not_at_joint_limits():
    core = AdapterCore(CFG)
    run(core, 0.1)
    warmup = len(core.gate_history)
    core.push_chunk(shift_ee(core.current_target, "left", np.array([1.0, 0, 0]), now=0.1), now=0.1)
    frames = run(core, 12.0, t0=0.1)
    assert core.last_log["state"] == "HOLD"
    assert frames[-1]["upper_body_position"] == frames[-10]["upper_body_position"]  # standing still
    assert any(l == "hold" for l in core.gate_history)
    # The reach gate latched HOLD long before the 1 m chunk (about 7 s) ran out, and at the pose sent then.
    first_hold = core.gate_history.index("hold") - warmup
    assert first_hold < 250
    np.testing.assert_allclose(
        frames[first_hold]["upper_body_position"], frames[-1]["upper_body_position"], atol=1e-3
    )
    assert core.last_log["e_pos_sent"]["left"] < 0.01  # the hold target is the held pose, not the far one
    assert core.gate_history.count("hold") == 1


def test_feedback_loss_sends_ten_stop_frames_then_nothing():
    core = AdapterCore(CFG)
    run(core, 0.2)
    late = run(core, 1.0, t0=0.2, feedback=None)
    stops = stop_run(late)
    assert len(stops) == adapter.STOP_FRAMES == 10
    i = stops[0]
    assert all(f is not None and not f["stop"] for f in late[:i])  # HOLD frames until the 0.5 s timeout
    assert late[i + 10 :] and all(f is None for f in late[i + 10 :])
    assert core.last_log["state"] == "SAFE_STOP"
    frame_from_mapping(late[i])  # the stop frame is a valid bridge frame too


def test_nan_feedback_is_treated_as_missing():
    core = AdapterCore(CFG)
    bad = fb()
    bad["body_q_measured"][15] = float("nan")
    assert core.tick(0.0, bad) is None


def test_grip_primitive_reaches_calibrated_pinch():
    core = AdapterCore(CFG)
    run(core, 0.1)
    core.push_chunk(grip(core.current_target, "right", 1.0, now=0.1), now=0.1)
    frames = run(core, 1.0, t0=0.1)
    np.testing.assert_allclose(frames[-1]["right_hand_joints"], DEX3_PINCH["right"], atol=1e-5)
    np.testing.assert_allclose(frames[-1]["left_hand_joints"], np.zeros(7), atol=1e-6)


def _fist_feedback():
    lh, rh = np.zeros(7), np.zeros(7)
    lh[5], rh[5] = -1.552, 1.571  # the deploy's default fist: index_0 reads beyond the pinch pose
    return fb(lh=lh, rh=rh)


def test_seed_grip_is_open_even_when_measured_hands_are_a_fist():
    core = AdapterCore(CFG, ik=IK)
    frame = core.tick(0.0, _fist_feedback())
    assert core.measured.left_grip == 1.0 and core.measured.right_grip == 1.0  # the fist is still logged as measured
    np.testing.assert_array_equal(frame["left_hand_joints"], np.zeros(7))
    np.testing.assert_array_equal(frame["right_hand_joints"], np.zeros(7))
    # A later grip primitive still closes the hand.
    core.push_chunk(grip(core.current_target, "right", 1.0, now=0.02), now=0.02)
    frames = run(core, 1.0, t0=0.02, feedback=_fist_feedback)
    np.testing.assert_allclose(frames[-1]["right_hand_joints"], DEX3_PINCH["right"], atol=1e-5)
    np.testing.assert_allclose(frames[-1]["left_hand_joints"], np.zeros(7), atol=1e-6)


def _no_run(*_):
    raise AssertionError("_run must not be reached")


def test_uncalibrated_config_refuses_to_start(tmp_path, capsys, monkeypatch):
    ops = tmp_path / "ops.jsonl"
    ops.write_text('{"op": "wait", "seconds": 0.5}\n')
    argv = ["--config", str(CFG_PATH), "--source", "primitives", "--input", str(ops), "--log", str(tmp_path / "l.jsonl")]
    monkeypatch.setattr(adapter, "_run", _no_run)
    assert main(argv) == 2
    assert "not calibrated" in capsys.readouterr().err
    # With the flag the same arguments reach the loop.
    monkeypatch.setattr(adapter, "_run", lambda args, cfg, ops, replay: 42 if len(ops) == 1 and replay is None else -1)
    assert main(argv + ["--allow-uncalibrated"]) == 42


# ---- extra tests for decisions the brief could not know ----


def test_adapter_filter_uses_005_and_bridge_default_is_untouched():
    assert MAX_JOINT_STEP == 0.05
    assert BridgeConfig().max_joint_step == 0.03


def test_nan_feedback_after_seeding_does_not_refresh_and_leads_to_safe_stop():
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.2)
    bad = fb()
    bad["left_hand_q"][2] = float("nan")
    late = run(core, 1.0, t0=0.2, feedback=lambda: bad)
    assert len(stop_run(late)) == 10 and late[-1] is None


def test_body_q_fallback_field_is_accepted_like_the_bridge():
    f = fb()
    f["body_q"] = f.pop("body_q_measured")
    frame = AdapterCore(CFG, ik=IK).tick(0.0, f)
    np.testing.assert_allclose(frame["upper_body_position"], STANDING, atol=1e-6)


def test_ik_exception_becomes_hold_and_never_escapes_tick():
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.1)
    before = core.tick(0.1, fb())["upper_body_position"]
    assert core.push_chunk(shift_ee(core.current_target, "left", np.array([0.05, 0, 0]), now=0.12), now=0.12)

    def boom(*_):
        raise RuntimeError("no solution")

    real_solve, IK.solve = IK.solve, boom
    try:
        frames = run(core, 0.2, t0=0.12)
    finally:
        IK.solve = real_solve
    assert all(f is not None and f["upper_body_position"] == before for f in frames)
    assert core.last_log["state"] == "HOLD" and core.last_log["gate"] == "hold"


def test_reach_hold_stops_at_sent_pose_and_next_chunk_starts_there():
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.1)
    core.push_chunk(shift_ee(core.current_target, "left", np.array([1.0, 0, 0]), now=0.1), now=0.1)
    run(core, 6.0, t0=0.1)
    assert "hold" in core.gate_history and core.last_log["state"] == "HOLD"
    held = np.array(core.last_log["upper_body_position"])
    assert np.max(np.abs(held - STANDING)) > 0.2  # it did stop away from the start pose
    # The next primitive starts from the held pose and is tracked again.
    assert core.push_chunk(shift_ee(core.current_target, "left", np.array([-0.05, 0, 0]), now=6.2), now=6.2)
    frames = run(core, 2.0, t0=6.2)
    assert core.last_log["state"] == "HOLD" and core.last_log["e_pos_sent"]["left"] < 0.01
    assert core.gate_history.count("hold") == 1
    assert np.max(np.abs(np.array(frames[-1]["upper_body_position"]) - held)) > 0.02


def _palm_dist(frame):
    q = np.array(frame["upper_body_position"])
    return np.linalg.norm(IK.fk_frame(q, "left_hand_palm_link")[:3, 3] - IK.fk_frame(q, "right_hand_palm_link")[:3, 3])


def test_hands_too_close_holds_and_does_not_send_the_candidate():
    core = AdapterCore(CFG, ik=IK)
    frames = run(core, 0.1)
    logs = [dict(core.last_log)] * len(frames)
    t = 0.1
    for side, dy in (("left", -0.30), ("right", 0.30)):  # bring the hands together, one arm at a time
        core.push_chunk(shift_ee(core.current_target, side, np.array([0.0, dy, 0.0]), now=t), now=t)
        for _ in range(160):
            frames.append(core.tick(t, follow(core)))
            logs.append(dict(core.last_log))
            t += 0.02
    reasons = [l["hold_reason"] for l in logs]
    assert "hands_too_close" in reasons and core.last_log["state"] == "HOLD"
    i = reasons.index("hands_too_close")
    assert logs[i]["palm_dist"] < 0.08  # the candidate was too close ...
    assert frames[i]["upper_body_position"] == frames[i - 1]["upper_body_position"]  # ... so the previous pose is sent
    assert frames[i]["stop"] is False and logs[i]["state"] == "HOLD"
    assert all(_palm_dist(f) >= 0.08 for f in frames)
    np.testing.assert_allclose(frames[-1]["upper_body_position"], frames[i]["upper_body_position"], atol=1e-3)


def test_fault_after_chunk_end_also_stops():
    # A short chunk to an unreachable pose runs out (state HOLD) before the reach gate fires.
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.1)
    far = core.current_target.left.copy()
    far[0, 3] += 0.6
    arm = se3_to_arm_target(far, 0.0)
    still = se3_to_arm_target(core.current_target.right, 0.0)
    assert core.push_chunk(CanonicalBimanualChunk(0.1, 0.02, "g1_pelvis", [arm] * 3, [still] * 3), now=0.1)
    frames = run(core, 4.0, t0=0.1)
    assert core.gate_history.count("hold") == 1 and core.last_log["state"] == "HOLD"
    assert core.last_log["e_pos_sent"]["left"] < 0.01
    np.testing.assert_allclose(frames[-1]["upper_body_position"], frames[-100]["upper_body_position"], atol=1e-3)

    # The next chunk starts from the held (sent) pose, not from the old rejected target 0.6 m away.
    held_q = np.array(frames[-1]["upper_body_position"])
    held = core.current_target
    np.testing.assert_allclose(held.left, core.scheduler.step(4.1)[1].left, atol=1e-9)
    assert np.linalg.norm(held.left[:3, 3] - far[:3, 3]) > 0.2
    assert core.push_chunk(shift_ee(held, "left", np.array([-0.05, 0, 0]), now=4.12), now=4.12)
    t, prev = 4.12, held_q
    for k in range(100):
        q = np.array(core.tick(t, follow(core))["upper_body_position"])
        tgt = core.current_target.left[:3, 3]
        if k < 10:  # 0.2 s: the whole 0.15 s blend
            assert np.linalg.norm(tgt - held.left[:3, 3]) < 0.02
            assert np.max(np.abs(q - prev)) < 0.02
        assert tgt[0] <= held.left[0, 3] + 1e-6  # never steps toward the far target (+x)
        assert np.max(np.abs(q - prev)) <= 0.05 + 1e-6
        prev, t = q, t + 0.02
    assert core.gate_history.count("hold") == 1
    assert core.last_log["state"] == "HOLD" and core.last_log["e_pos_sent"]["left"] < 0.01
    np.testing.assert_allclose(core.current_target.left[:3, 3], held.left[:3, 3] + [-0.05, 0, 0], atol=1e-6)


class _Clock:
    def __init__(self):
        self.t = 0.0

    def sleep(self, d):
        self.t += d


def _loop(ops, max_ticks, get_msg=None):
    core, clock, sent, tick_log = AdapterCore(CFG, ik=IK), _Clock(), [], io.StringIO()
    feeder = PrimitiveFeeder(CFG, ops)
    get_msg = get_msg or (lambda: follow(core))
    code = run_loop(
        core, get_msg, sent.append, tick_log, feeder=feeder, max_ticks=max_ticks, clock=lambda: clock.t, sleep=clock.sleep
    )
    return code, core, [f for f in sent if f is not None], [json.loads(l) for l in tick_log.getvalue().splitlines()]


def test_loop_returns_nonzero_after_an_aborted_sequence_and_keeps_holding():
    ops = [(1, {"op": "shift_ee", "side": "left", "dxyz": [1.0, 0, 0]}), (2, {"op": "wait", "seconds": 0.2})]
    code, core, sent, logs = _loop(ops, max_ticks=400)
    assert code == 3
    assert len(sent) == len(logs) == 400 and not any(f["stop"] for f in sent)  # still publishing HOLD frames
    assert logs[-1]["state"] == "HOLD" and sent[-1]["upper_body_position"] == sent[-20]["upper_body_position"]
    np.testing.assert_allclose(np.diff([l["t"] for l in logs]), 0.02, atol=1e-9)


def test_loop_returns_zero_when_the_sequence_finishes():
    code, core, sent, logs = _loop([(1, {"op": "shift_ee", "side": "left", "dxyz": [0.03, 0, 0]})], max_ticks=100)
    assert code == 0 and logs[-1]["state"] == "HOLD" and logs[-1]["e_pos_sent"]["left"] < 0.01


def test_loop_ctrl_c_sends_ten_stop_frames():
    calls = []

    def get_msg():
        calls.append(1)
        if len(calls) > 20:
            raise KeyboardInterrupt
        return fb()

    code, core, sent, logs = _loop([(1, {"op": "wait", "seconds": 5.0})], max_ticks=None, get_msg=get_msg)
    assert code == 0 and [f["stop"] for f in sent] == [False] * 20 + [True] * 10  # nothing after the stop frames
    assert logs[-1]["state"] == "SAFE_STOP"


def test_second_signal_during_stop_still_sends_all_stop_frames():
    core, clock, sent, tick_log, n = AdapterCore(CFG, ik=IK), _Clock(), [], io.StringIO(), [0, 0]

    def get_msg():
        n[0] += 1
        if n[0] > 20:
            raise KeyboardInterrupt
        return fb()

    def sleep(d):
        clock.sleep(d)
        n[1] += 1
        if n[1] == 23:  # third sleep inside stop(): the second Ctrl+C
            raise KeyboardInterrupt

    code = run_loop(core, get_msg, sent.append, tick_log, feeder=PrimitiveFeeder(CFG, [(1, {"op": "wait", "seconds": 5.0})]),
                    clock=lambda: clock.t, sleep=sleep)
    assert code == 0 and [f["stop"] for f in sent if f is not None] == [False] * 20 + [True] * 10
    assert json.loads(tick_log.getvalue().splitlines()[-1])["state"] == "SAFE_STOP"


def test_loop_returns_one_on_feedback_loss():
    calls = []

    def get_msg():
        calls.append(1)
        return fb() if len(calls) <= 10 else None

    code, core, sent, logs = _loop([(1, {"op": "wait", "seconds": 5.0})], max_ticks=200, get_msg=get_msg)
    stops = [f["stop"] for f in sent]
    assert code == 1 and stops == [False] * (len(sent) - 10) + [True] * 10
    assert len(logs) < 60


def test_feeder_runs_primitives_one_at_a_time():
    core = AdapterCore(CFG, ik=IK)
    feeder = PrimitiveFeeder(CFG, [(1, {"op": "shift_ee", "side": "left", "dxyz": [0.03, 0, 0]}), (2, {"op": "wait", "seconds": 0.2})])
    t, lines = 0.0, []
    for _ in range(150):
        core.tick(t, follow(core))
        feeder.step(core, t)
        lines.append(feeder.line)
        t += 0.02
    assert [l for k, l in enumerate(lines) if l != lines[k - 1] or k == 0] == [1, 2, None]
    assert feeder.aborted_line is None and core.last_log["state"] == "HOLD"


def test_feeder_aborts_the_sequence_after_a_fault_hold(caplog):
    core = AdapterCore(CFG, ik=IK)
    ops = [(4, {"op": "shift_ee", "side": "left", "dxyz": [1.0, 0, 0]}), (5, {"op": "wait", "seconds": 0.2}), (6, {"op": "wait", "seconds": 0.2})]
    feeder = PrimitiveFeeder(CFG, ops)
    t = 0.0
    with caplog.at_level("WARNING"):
        for _ in range(400):
            core.tick(t, follow(core))
            feeder.step(core, t)
            t += 0.02
    assert feeder.aborted_line == 4 and feeder.pending == []
    assert core.last_log["state"] == "HOLD" and core.gate_history.count("hold") == 1
    msgs = [r.message for r in caplog.records if "aborted" in r.message]
    assert len(msgs) == 1 and "line 4" in msgs[0] and "2 later lines dropped" in msgs[0]


def test_source_base_chunk_is_mapped_to_pelvis_tcp():
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.1)
    m = core.measured
    inv = np.linalg.inv
    # The measured pose expressed in each arm's source base frame must map back to itself.
    src = {
        s: g1_wrist_to_source_tcp(CFG, s, getattr(m, s) @ inv(CFG.wrist_T_pinch_tcp[s])) for s in ("left", "right")
    }
    chunk = CanonicalBimanualChunk(
        0.1, 1 / 15, "source_base", [se3_to_arm_target(src["left"], 0.0)] * 5, [se3_to_arm_target(src["right"], 0.0)] * 5
    )
    assert core.push_chunk(chunk, now=0.1)
    frames = run(core, 1.0, t0=0.1)
    np.testing.assert_allclose(core.current_target.left, m.left, atol=1e-6)
    np.testing.assert_allclose(core.current_target.right, m.right, atol=1e-6)
    np.testing.assert_allclose(frames[-1]["upper_body_position"], STANDING, atol=0.01)


def test_delta_chunk_starts_from_measured_pose():
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.1)
    m = core.measured
    zero = se3_to_arm_target(np.eye(4), 0.0)  # zero delta
    chunk = CanonicalBimanualChunk(0.1, 1 / 15, "ee_delta_chunk_start", [zero] * 5, [zero] * 5)
    assert core.push_chunk(chunk, now=0.1)
    run(core, 1.0, t0=0.1)
    np.testing.assert_allclose(core.current_target.left, m.left, atol=1e-6)
    np.testing.assert_allclose(core.current_target.right, m.right, atol=1e-6)


def test_push_chunk_rejected_before_feedback_and_on_bad_rotation():
    core = AdapterCore(CFG, ik=IK)
    zero = se3_to_arm_target(np.eye(4), 0.0)
    for conv in ("g1_pelvis", "source_base", "ee_delta_chunk_start"):
        assert not core.push_chunk(CanonicalBimanualChunk(0.0, 0.02, conv, [zero], [zero]), now=0.0)
    run(core, 0.1)
    bad = se3_to_arm_target(np.zeros((4, 4)), 0.0)  # zero-length rot6d
    assert not core.push_chunk(CanonicalBimanualChunk(0.1, 0.02, "source_base", [bad], [bad]), now=0.1)


def test_request_stop_gives_ten_stop_frames():
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.1)
    core.scheduler.request_stop()
    frames = run(core, 0.4, t0=0.1)
    assert stop_run(frames) == list(range(10))
    # Nothing was ever commanded before feedback, so there is nothing to stop.
    idle = AdapterCore(CFG, ik=IK)
    idle.scheduler.request_stop()
    assert idle.tick(0.0, None) is None


def test_primitive_chunk_builds_every_op():
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.1)
    cur = core.current_target
    T = cur.left.tolist()
    ops = [
        {"op": "move_tcp", "side": "left", "T": T},
        {"op": "move_ee", "side": "left", "T": T},
        {"op": "shift_ee", "side": "right", "dxyz": [0.02, 0, 0]},
        {"op": "rotate_ee", "side": "right", "rotvec": [0, 0, 0.1]},
        {"op": "grip", "side": "left", "closed": 1.0},
        {"op": "wait", "seconds": 0.1},
    ]
    for op in ops:
        chunk = primitive_chunk(CFG, op, cur, 0.1)
        assert chunk.frame_convention == "g1_pelvis" and len(chunk.left) == len(chunk.right) > 0
    with pytest.raises(ValueError):
        primitive_chunk(CFG, {"op": "jump"}, cur, 0.1)


def test_load_primitives_rejects_bad_lines(tmp_path):
    good = tmp_path / "good.jsonl"
    good.write_text('{"op": "wait", "seconds": 0.5}\n\n{"op": "grip", "side": "left", "closed": 1.0}\n')
    assert [(n, o["op"]) for n, o in load_primitives(CFG, good)] == [(1, "wait"), (3, "grip")]
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"op": "grip", "side": "left", "closed": 2.0}\n')
    with pytest.raises(ValueError):
        load_primitives(CFG, bad)


def test_main_checks_inputs_before_opening_zmq(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter, "_run", _no_run)  # a missing check fails here; it does not hang on sockets
    log = str(tmp_path / "l.jsonl")
    base = ["--config", str(CFG_PATH), "--allow-uncalibrated", "--log", log]
    assert main(base + ["--source", "primitives", "--input", str(tmp_path / "missing.jsonl")]) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"op": "jump"}\n')
    assert main(base + ["--source", "primitives", "--input", str(bad)]) == 2
    npz = tmp_path / "bad.npz"
    np.savez(npz, raw=np.zeros((4, 19)), step_dt_s=1 / 15, pose_mode="absolute")
    assert main(base + ["--source", "replay", "--input", str(npz)]) == 2
    assert main(["--record-only"]) == 2  # nothing to record into
    assert main(["--source", "primitives", "--input", str(bad)]) == 2  # no --config / --log


# ---- fix round 1 ----


def _body(upper17):
    return np.array(fb(upper17)["body_q_measured"])


def _waist_pitch(v):
    q = STANDING.copy()
    q[2] = v
    return q


def test_start_pose_outside_limits_does_not_seed(caplog):
    core = AdapterCore(CFG, ik=IK)
    with caplog.at_level("ERROR"):
        frames = run(core, 1.5, feedback=lambda: fb(_waist_pitch(0.60)))  # adapter limit is 0.45
    assert all(f is None for f in frames) and core.last_log["state"] == "IDLE_UNSEEDED"
    errs = [r.message for r in caplog.records if "outside the adapter limit" in r.message]
    assert len(errs) == 2  # t = 0 and t = 1: at most once per second
    assert "waist_pitch_joint" in errs[0] and "0.600" in errs[0] and "0.450" in errs[0]
    assert not core.push_chunk(shift_ee(_pair(), "left", np.array([0.01, 0, 0]), now=1.5), now=1.5)
    # The first feedback inside the limits seeds; the frame is the measured pose, with no jump.
    frame = core.tick(1.5, fb(_waist_pitch(0.40)))
    np.testing.assert_allclose(frame["upper_body_position"], _waist_pitch(0.40), atol=1e-6)
    assert core.last_log["state"] == "HOLD"


def _pair():
    l, r = IK.fk_wrists(STANDING)
    return adapter.TargetPair(l, r, 0.0, 0.0)


def _with(index, value):
    q = STANDING.copy()
    q[index] = value
    return q


@pytest.mark.parametrize(
    "pose",
    [
        _waist_pitch(0.46),
        _waist_pitch(0.45 + 0.049),  # just inside the margin (limit 0.45, margin = one filter step)
        _waist_pitch(-0.25 - 0.049),
        _with(5, 0.15),  # left shoulder roll: IK limit 0.19, deploy standing pose 0.20
        _with(6, -0.15),  # right shoulder roll
    ],
)
def test_start_pose_inside_margin_seeds_without_a_jump(pose):
    core = AdapterCore(CFG, ik=IK)
    frames = run(core, 0.2, feedback=lambda: fb(pose))
    assert all(f is not None for f in frames)
    q = np.array([f["upper_body_position"] for f in frames])
    assert np.max(np.abs(q[0] - pose)) <= 0.05 + 1e-6
    assert np.max(np.abs(np.diff(q, axis=0))) <= 0.05 + 1e-6


@pytest.mark.parametrize("pose", [_waist_pitch(0.45 + 0.051), _waist_pitch(-0.25 - 0.051), _with(5, 0.19 - 0.051)])
def test_start_pose_just_outside_margin_does_not_seed(pose):
    core = AdapterCore(CFG, ik=IK)
    assert all(f is None for f in run(core, 0.2, feedback=lambda: fb(pose)))
    assert core.last_log["state"] == "IDLE_UNSEEDED" and not core.seeded


def test_seed_margin_is_one_filter_step():
    assert adapter.SEED_LIMIT_MARGIN == MAX_JOINT_STEP == 0.05


def test_bad_feedback_is_logged_at_most_once_per_second(caplog):
    core = AdapterCore(CFG, ik=IK)
    bad = fb()
    bad["body_q_measured"][15] = float("nan")
    with caplog.at_level("WARNING"):
        run(core, 1.5, feedback=lambda: bad)
    msgs = [r.message for r in caplog.records if "feedback ignored" in r.message]
    assert len(msgs) == 2 and "body_q" in msgs[0]


def test_unknown_fault_in_tick_gives_ten_stop_frames_then_none():
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.1)

    def boom(now):
        raise RuntimeError("scheduler broke")

    core.scheduler.step = boom
    f = core.tick(0.1, fb())
    assert f is not None and f["stop"] is True and core.last_log["state"] == "SAFE_STOP"
    np.testing.assert_allclose(f["upper_body_position"], STANDING, atol=0.01)
    assert stop_run([f] + run(core, 0.4, t0=0.12)) == list(range(10))


def test_non_finite_ik_result_holds_and_is_never_sent(caplog, monkeypatch):
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.1)
    before = core.tick(0.1, fb())["upper_body_position"]
    assert core.push_chunk(shift_ee(core.current_target, "left", np.array([0.05, 0, 0]), now=0.12), now=0.12)
    monkeypatch.setattr(IK, "solve", lambda l, r: np.full(17, np.nan))
    with caplog.at_level("WARNING"):
        frames = run(core, 0.3, t0=0.12)
    assert all(f["upper_body_position"] == before for f in frames)
    assert np.all(np.isfinite([f["upper_body_position"] for f in frames]))
    assert core.last_log["state"] == "HOLD" and core.last_log["hold_reason"] == "ik_error"
    assert sum("IK failed" in r.message for r in caplog.records) == 1  # 15 failing ticks, one line
    assert sum("fault hold" in r.message for r in caplog.records) == 1


def test_non_finite_residual_on_one_side_holds_at_once(monkeypatch):
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.1)
    assert core.push_chunk(shift_ee(core.current_target, "left", np.array([0.05, 0, 0]), now=0.1), now=0.1)
    # NaN only on the right side: the builtin max(0.001, nan) would hide it.
    monkeypatch.setattr(
        core, "_errors", lambda wrist, q: ({"left": 0.001, "right": float("nan")}, {"left": 0.0, "right": float("nan")})
    )
    f = core.tick(0.1, fb())
    assert core.last_log["gate"] == "hold" and core.last_log["hold_reason"] == "reach"
    assert core.last_log["state"] == "HOLD" and f["stop"] is False
    assert core.scheduler.step(0.1)[0].name == "HOLD"  # the chunk was dropped


def _loop2(max_ticks, get_msg=None, **kw):
    core, clock, sent, tick_log = AdapterCore(CFG, ik=IK), _Clock(), [], kw.pop("tick_log", None) or io.StringIO()
    get_msg = get_msg or (lambda: follow(core))
    code = run_loop(core, get_msg, sent.append, tick_log, max_ticks=max_ticks, clock=lambda: clock.t, sleep=clock.sleep, **kw)
    lines = tick_log.getvalue().splitlines() if isinstance(tick_log, io.StringIO) else tick_log.lines
    return code, core, [f for f in sent if f is not None], [json.loads(l) for l in lines], clock


def test_loop_feedback_source_exception_sends_ten_stop_frames():
    calls = []

    def get_msg():
        calls.append(1)
        if len(calls) == 20:
            raise ValueError("bad msgpack")
        return fb()

    code, core, sent, logs, _ = _loop2(200, get_msg)
    assert code == 1 and len(calls) == 20
    assert [f["stop"] for f in sent] == [False] * 19 + [True] * 10
    assert logs[-1]["state"] == "SAFE_STOP"


def test_loop_log_write_exception_sends_ten_stop_frames():
    class Sink:
        lines = []

        def write(self, text):
            if len(self.lines) == 20:
                raise OSError("disk full")
            self.lines.append(text)

    code, core, sent, logs, _ = _loop2(200, tick_log=Sink())
    assert code == 1
    # 21 normal frames (the 21st write failed), then the stop frames
    assert [f["stop"] for f in sent] == [False] * 21 + [True] * 10


def test_loop_fault_before_the_first_primitive_aborts_and_returns_nonzero(caplog):
    ops = [(7, {"op": "wait", "seconds": 0.2}), (8, {"op": "wait", "seconds": 0.2})]
    with caplog.at_level("WARNING"):
        code, core, sent, logs, _ = _loop2(50, lambda: fb(PALMS_CLOSE), feeder=PrimitiveFeeder(CFG, ops))
    assert code == 3
    assert all(l["hold_reason"] == "hands_too_close" and l["state"] == "HOLD" for l in logs)
    assert len(sent) == 50 and all(f["upper_body_position"] == sent[0]["upper_body_position"] for f in sent)
    aborted = [r.message for r in caplog.records if "aborted" in r.message]
    assert len(aborted) == 1 and "line 7" in aborted[0] and "1 later lines dropped" in aborted[0]
    assert sum("fault hold (hands_too_close)" in r.message for r in caplog.records) == 1


def _replay_kw(dx, steps=30, start=STANDING):
    """Absolute source-frame chunk: both TCPs start at the pose of `start`, the left one moves dx along x."""
    raw = np.tile(g1_state_to_source_ee20(IK, CFG, _body(start), np.zeros(7), np.zeros(7)), (steps, 1))
    raw[:, 0] += np.linspace(0.0, dx, steps)
    return {"raw": raw, "step_dt_s": 1 / 15, "pose_mode": "absolute"}


def _runs(states):
    return [x for k, x in enumerate(states) if k == 0 or x != states[k - 1]]


def test_load_replay_and_loop_replay_branch(tmp_path):
    npz = tmp_path / "replay.npz"
    np.savez(npz, **_replay_kw(0.04))
    kw = load_replay(CFG, npz)
    assert kw["raw"].shape == (30, 20) and kw["pose_mode"] == "absolute" and abs(kw["step_dt_s"] - 1 / 15) < 1e-12
    code, core, sent, logs, _ = _loop2(200, replay=kw)
    states = [l["state"] for l in logs]
    # First the approach to the first replay pose (here: zero distance), then the replay itself.
    assert _runs(states) == ["HOLD", "RAMP_TO_TRACK", "TRACKING"] * 2 + ["HOLD"]
    assert code == 0 and logs[-1]["e_pos_sent"]["left"] < 0.01
    start = np.array(logs[0]["target_tcp"]["left"])[:3, 3]
    np.testing.assert_allclose(np.array(logs[-1]["target_tcp"]["left"])[:3, 3], start + [0.04, 0, 0], atol=1e-6)
    np.testing.assert_allclose(logs[-1]["target_tcp"]["right"], logs[0]["target_tcp"]["right"], atol=1e-6)
    with pytest.raises(ValueError):
        np.savez(npz, **{**_replay_kw(0.04), "pose_mode": "delta_chunk_start"})
        load_replay(CFG, npz)  # does not match the config


def test_loop_replay_out_of_reach_returns_nonzero():
    code, core, sent, logs, _ = _loop2(400, replay=_replay_kw(0.8))
    assert code == 3 and logs[-1]["state"] == "HOLD"
    assert [l["hold_reason"] for l in logs if l["hold_reason"]] == ["reach"]
    assert not any(f["stop"] for f in sent) and len(sent) == 400


def test_loop_rejected_replay_chunk_returns_nonzero(caplog):
    kw = _replay_kw(0.04)
    kw["raw"][:, 3:9] = 0.0  # zero-length rot6d: decodes, but the chunk is not valid
    with caplog.at_level("WARNING"):
        code, core, sent, logs, _ = _loop2(30, replay=kw)
    assert code == 3 and len(sent) == 30 and {l["state"] for l in logs} == {"HOLD"}
    assert sum("REJECTED" in r.message and r.levelname == "WARNING" for r in caplog.records) == 1


def _reanchor_run(op, reanchor):
    """Seed at STANDING, then both shoulders sag by 0.05 rad; run one primitive. Returns (target, measured)."""
    moved = STANDING.copy()
    moved[3:5] += 0.05
    core = AdapterCore(CFG, ik=IK)
    feeder = PrimitiveFeeder(CFG, [(1, op)], reanchor_measured=reanchor)
    t = 0.0
    for k in range(60):
        core.tick(t, fb(STANDING if k == 0 else moved))
        if k >= 5:
            feeder.step(core, t)
        t += 0.02
    assert feeder.aborted_line is None and feeder.pending == [] and core.last_log["state"] == "HOLD"
    return core.current_target, core.measured


def test_reanchor_measured_starts_only_absolute_moves_from_the_measured_pose():
    standing = _pair()
    tcp = {s: getattr(standing, s) @ CFG.wrist_T_pinch_tcp[s] for s in ("left", "right")}
    assert np.linalg.norm(_reanchor_run({"op": "wait", "seconds": 0.1}, False)[1].right[:3, 3] - tcp["right"][:3, 3]) > 0.005
    move = {"op": "move_tcp", "side": "left", "T": tcp["left"].tolist()}
    # Absolute move: the start pose is the measured one, so the arm that does not move holds where it is.
    target, measured = _reanchor_run(move, reanchor=True)
    np.testing.assert_allclose(target.right, measured.right, atol=1e-9)
    np.testing.assert_allclose(target.left, tcp["left"], atol=1e-9)
    target, measured = _reanchor_run(move, reanchor=False)
    np.testing.assert_allclose(target.right, tcp["right"], atol=1e-9)
    # wait / grip / relative moves never re-anchor: the commanded pose stays the one last commanded.
    for op in (
        {"op": "wait", "seconds": 0.1},
        {"op": "grip", "side": "left", "closed": 0.5, "duration_s": 0.1},
        {"op": "shift_ee", "side": "left", "dxyz": [0.0, 0.0, 0.0]},
        {"op": "rotate_ee", "side": "left", "rotvec": [0.0, 0.0, 0.0]},
    ):
        target, _ = _reanchor_run(op, reanchor=True)
        np.testing.assert_allclose(target.left, tcp["left"], atol=1e-9)
        np.testing.assert_allclose(target.right, tcp["right"], atol=1e-9)


def test_reanchor_measured_does_not_drift_over_waits_with_a_constant_sag():
    core = AdapterCore(CFG, ik=IK)
    feeder = PrimitiveFeeder(CFG, [(k, {"op": "wait", "seconds": 1.0}) for k in range(1, 9)], reanchor_measured=True)

    def sagging():  # the left shoulder always hangs 0.03 rad below the command
        q = core._sent.copy() if core.seeded else STANDING.copy()
        q[3] += 0.03 if core.seeded else 0.0
        return fb(q)

    t, start = 0.0, None
    for _ in range(450):
        core.tick(t, sagging())
        start = start if start is not None else core.current_target.left
        feeder.step(core, t)
        t += 0.02
    assert feeder.pending == [] and feeder.line is None and feeder.aborted_line is None
    assert np.linalg.norm(core.current_target.left[:3, 3] - start[:3, 3]) < 1e-3


def test_record_only_loop_writes_numpy_feedback_as_json():
    clock, fb_log = _Clock(), io.StringIO()
    msg = {k: np.asarray(v) for k, v in fb().items()} | {"base_trans_measured": np.array([0.0, 0.0, 0.79]), "index": np.int64(3)}
    code = run_loop(None, lambda: msg, None, None, fb_log=fb_log, max_ticks=5, clock=lambda: clock.t, sleep=clock.sleep)
    rows = [json.loads(l) for l in fb_log.getvalue().splitlines()]
    assert code == 0 and len(rows) == 5
    assert len(rows[0]["body_q_measured"]) == 29 and rows[0]["base_trans_measured"] == [0.0, 0.0, 0.79] and rows[0]["index"] == 3
    np.testing.assert_allclose([r["t"] for r in rows], np.arange(5) * 0.02, atol=1e-9)


def test_loop_has_no_catch_up_burst_after_a_late_tick():
    clock, calls, times = _Clock(), [], []

    def get_msg():
        calls.append(1)
        times.append(clock.t)
        if len(calls) == 5:
            clock.t += 0.1  # one tick takes 100 ms
        return None

    run_loop(None, get_msg, None, None, max_ticks=10, clock=lambda: clock.t, sleep=clock.sleep)
    gaps = np.diff(times)
    assert np.isclose(gaps[4], 0.1) and np.all(gaps >= 0.02 - 1e-9)
    np.testing.assert_allclose(np.delete(gaps, 4), 0.02, atol=1e-9)


@pytest.mark.parametrize("interrupt", [False, True])
def test_loop_that_never_seeds_returns_nonzero(caplog, interrupt):
    calls = []

    def get_msg():
        calls.append(1)
        if interrupt and len(calls) > 30:
            raise KeyboardInterrupt
        return fb(_waist_pitch(0.60))  # always outside the limits

    ops = [(1, {"op": "wait", "seconds": 0.2})]
    with caplog.at_level("ERROR"):
        code, core, sent, logs, _ = _loop2(None if interrupt else 60, get_msg, feeder=PrimitiveFeeder(CFG, ops))
    assert code == 3 and sent == [] and not core.seeded
    assert all(l["state"] == "IDLE_UNSEEDED" for l in logs[:30])
    assert sum("never seeded" in r.message for r in caplog.records) == 1


def test_loop_that_seeded_and_idles_returns_zero():
    code, core, sent, logs, _ = _loop2(20)  # no source at all: just HOLD frames
    assert code == 0 and len(sent) == 20


# ---- final fix wave ----

# The deploy's hand command when no hand command is active; it echoes this in *_hand_q_measured.
FIST = [0.0, 0.0, 1.75, -1.57, -1.75, -1.57, -1.75]


def test_hand_state_is_read_from_hand_q_not_from_the_command_echo():
    f = fb()  # open hands in left_hand_q / right_hand_q
    f["left_hand_q_measured"] = f["right_hand_q_measured"] = FIST
    core = AdapterCore(CFG, ik=IK)
    frame = core.tick(0.0, f)
    assert core.measured.left_grip == 0.0 and core.measured.right_grip == 0.0  # seeded open
    np.testing.assert_allclose(frame["left_hand_joints"], np.zeros(7), atol=1e-6)  # the measured open hand ...
    assert np.max(np.abs(np.array(frame["left_hand_joints"]) - DEX3_PINCH["left"])) > 1.0  # ... not the pinch pose
    # The echo alone is not a hand measurement: no seed.
    echo_only = {"body_q_measured": f["body_q_measured"], "left_hand_q_measured": FIST, "right_hand_q_measured": FIST}
    assert AdapterCore(CFG, ik=IK).tick(0.0, echo_only) is None


def test_reach_gate_fires_when_chunks_arrive_faster_than_its_streak():
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.1)
    far = core.current_target.left.copy()
    far[0, 3] += 0.6  # out of reach
    arm, still = se3_to_arm_target(far, 0.0), se3_to_arm_target(core.current_target.right, 0.0)
    t, reasons = 0.1, []
    for k in range(300):  # 6 s, a new chunk every 0.16 s
        if k % 8 == 0:
            assert core.push_chunk(CanonicalBimanualChunk(t, 0.02, "g1_pelvis", [arm] * 50, [still] * 50), now=t)
        core.tick(t, follow(core))
        reasons.append(core.last_log["hold_reason"])
        t += 0.02
    assert "reach" in reasons[:20]  # within about 0.3 s


BENT = _with(9, STANDING[9] - 0.9)  # left elbow: the left TCP is 0.26 m from its standing position


def test_replay_starts_with_a_speed_limited_approach():
    first = IK.fk_wrists(BENT)[0] @ CFG.wrist_T_pinch_tcp["left"]
    code, core, sent, logs, _ = _loop2(400, replay=_replay_kw(0.04, start=BENT))
    tcp = np.array([l["target_tcp"]["left"] for l in logs])[:, :3, 3]
    assert np.linalg.norm(first[:3, 3] - tcp[0]) > 0.25
    assert np.max(np.linalg.norm(np.diff(tcp, axis=0), axis=1)) / 0.02 <= 0.15 + 0.005  # m/s, move_tcp limit
    step = np.abs(np.diff([f["upper_body_position"] for f in sent], axis=0)).max(axis=1)
    saturated = "".join("x" if x >= 0.05 - 1e-6 else " " for x in step).split()
    assert max(map(len, saturated), default=0) <= 3
    # The approach ends in HOLD at the first replay pose; then the replay runs to its end.
    states = [l["state"] for l in logs]
    assert code == 0 and _runs(states) == ["HOLD", "RAMP_TO_TRACK", "TRACKING"] * 2 + ["HOLD"]
    replay_start = [k for k in range(1, len(states)) if (states[k - 1], states[k]) == ("HOLD", "RAMP_TO_TRACK")][1]
    np.testing.assert_allclose(logs[replay_start - 1]["target_tcp"]["left"], first, atol=1e-6)
    assert abs(np.linalg.norm(tcp[-1] - first[:3, 3]) - 0.04) < 1e-6 and logs[-1]["e_pos_sent"]["left"] < 0.01


def test_replay_is_not_pushed_when_the_approach_ends_in_a_fault_hold():
    kw = _replay_kw(0.04)
    kw["raw"][:, 0] += 0.8  # the first replay pose is out of reach
    code, core, sent, logs, _ = _loop2(600, replay=kw)
    states = [l["state"] for l in logs]
    assert code == 3 and _runs(states) == ["HOLD", "RAMP_TO_TRACK", "TRACKING", "HOLD"]
    assert [l["hold_reason"] for l in logs if l["hold_reason"]] == ["reach"]


def _bent_move(core, t):
    # 1.3 rad: with the adapter's posture regularization the IK shares a smaller bend over several joints,
    # so 0.9 rad no longer moves the elbow past the 0.5 rad watchdog limit.
    tcp = IK.fk_wrists(_with(9, STANDING[9] - 1.3))[0] @ CFG.wrist_T_pinch_tcp["left"]
    assert core.push_chunk(adapter.prim.move_tcp(core.current_target, "left", tcp, t), now=t)


def test_watchdog_safe_stops_when_the_robot_does_not_follow(caplog):
    assert adapter.CMD_MEAS_MAX_RAD == 0.5 and adapter.CMD_MEAS_MAX_S == 0.5
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.1)
    _bent_move(core, 0.1)
    with caplog.at_level("ERROR"):
        frames = run(core, 4.0, t0=0.1, feedback=fb)  # measured frozen at the standing pose
    stops = stop_run(frames)
    assert len(stops) == 10 and core.last_log["state"] == "SAFE_STOP"
    assert core.last_log["hold_reason"] == "cmd_meas_mismatch"
    dev = [np.max(np.abs(np.array(f["upper_body_position"]) - STANDING)) for f in frames[: stops[0]]]
    over = next(k for k, d in enumerate(dev) if d > 0.5)
    assert all(d > 0.5 for d in dev[over:])
    assert 0.5 <= (stops[0] - over) * 0.02 <= 0.56  # about 0.5 s above the limit, measured against the frame before
    errs = [r.message for r in caplog.records if "does not follow" in r.message]
    assert len(errs) == 1 and "left_elbow_joint" in errs[0] and "0.600" in errs[0]  # joint, measured value


def test_watchdog_does_not_trip_when_the_robot_follows_with_a_lag():
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.1)
    _bent_move(core, 0.1)
    sent, t = [STANDING] * 5, 0.1  # the robot is where the adapter sent it 0.1 s ago
    for _ in range(200):
        f = core.tick(t, fb(sent[-5]))
        assert f is not None and not f["stop"]
        sent.append(np.array(f["upper_body_position"]))
        t += 0.02
    assert core.last_log["state"] == "HOLD" and core.last_log["hold_reason"] is None
    assert np.max(np.abs(sent[-1] - STANDING)) > 0.6  # the command did move far


def test_watchdog_needs_the_deviation_to_last():
    core = AdapterCore(CFG, ik=IK)
    run(core, 0.1)
    t = 0.1
    for k in range(100):  # 0.4 s off by 0.6 rad, then back, again and again
        off = _with(9, STANDING[9] + (0.6 if k % 25 < 20 else 0.0))
        assert not core.tick(t, fb(off))["stop"]
        t += 0.02


def test_feedback_key_t_cannot_overwrite_the_receive_time():
    clock, fb_log = _Clock(), io.StringIO()
    run_loop(None, lambda: {"t": 999.0, "x": 1}, None, None, fb_log=fb_log, max_ticks=3, clock=lambda: clock.t, sleep=clock.sleep)
    rows = [json.loads(l) for l in fb_log.getvalue().splitlines()]
    np.testing.assert_allclose([r["t"] for r in rows], [0.0, 0.02, 0.04], atol=1e-9)


def test_run_installs_sigterm_and_sighup_as_ctrl_c(monkeypatch):
    import signal

    seen = {}
    monkeypatch.setattr(signal, "signal", lambda sig, handler: seen.setdefault(sig, handler))
    monkeypatch.setattr(adapter, "run_loop", lambda *a, **k: 7)
    args = adapter.build_arg_parser().parse_args(["--record-only", "--record-feedback", "/dev/null", "--feedback-port", "5999"])
    assert adapter._run(args, None, None, None) == 7
    assert seen == {signal.SIGTERM: signal.default_int_handler, signal.SIGHUP: signal.default_int_handler}


def test_delta_replay_is_resolved_once_not_again_after_the_approach():
    # Constant +3 cm delta on the left arm. Resolving it again after the approach would command +6 cm.
    row = np.array([0.03, 0, 0, 1, 0, 0, 1, 0, 0, 0] + [0, 0, 0, 1, 0, 0, 1, 0, 0, 0], dtype=float)
    kw = {"raw": np.tile(row, (30, 1)), "step_dt_s": 1 / 15, "pose_mode": "delta_chunk_start"}
    code, core, sent, logs, _ = _loop2(400, replay=kw)
    states = [l["state"] for l in logs]
    assert code == 0 and _runs(states) == ["HOLD", "RAMP_TO_TRACK", "TRACKING"] * 2 + ["HOLD"]
    start, end = (np.array(logs[k]["target_tcp"]["left"])[:3, 3] for k in (0, -1))
    assert abs(np.linalg.norm(end - start) - 0.03) < 2e-3
    np.testing.assert_allclose(logs[-1]["target_tcp"]["right"], logs[0]["target_tcp"]["right"], atol=2e-3)
