"""--seed-limiter-from reference: the bridge's first live frames ramp from the deploy's reference (body_q_target),
not from the measured pose. Runs the real `_send_zmq_json_loop` against an in-process fake ZMQ."""

import json
import queue
import sys
import threading
import time

import numpy as np
import pytest

from gear_sonic.utils.teleop import xr_upperbody_bridge as bridge
from gear_sonic.utils.teleop.xr_upperbody_bridge import G1_UPPER_BODY_JOINT_INDICES, unpack_bridge_message

msgpack = pytest.importorskip("msgpack")

STEP = 0.05
REF = np.linspace(-0.2, 0.2, 17).astype(np.float32)  # deploy reference (body_q_target upper-17)
MEAS = REF.copy()
MEAS[6] += 0.27  # measured differs by 0.27 rad (a wrist roll, as in A/B 1)
SOURCE = MEAS.copy()  # the adapter starts its IK from the measured pose


class _Stop(Exception):
    pass


class _Again(Exception):
    pass


class _Ctx:
    def __init__(self):
        self.source = queue.Queue()
        self.feedback_subs = []
        self.sent = []
        self.lock = threading.Lock()
        self.exit = None

    def socket(self, kind):
        return _Sock(self)

    def term(self):
        pass

    def feedback(self, ref=REF, meas=MEAS, with_ref=True):
        body_t, body_m = np.zeros(29), np.zeros(29)
        body_t[G1_UPPER_BODY_JOINT_INDICES], body_m[G1_UPPER_BODY_JOINT_INDICES] = ref, meas
        msg = {"body_q_measured": body_m.tolist(), "base_quat": [1.0, 0.0, 0.0, 0.0]}
        if with_ref:
            msg["body_q_target"] = body_t.tolist()
        raw = b"g1_debug" + msgpack.packb(msg, use_bin_type=True)
        with self.lock:
            for q in self.feedback_subs:
                q.put(raw)

    def frame(self, upper=SOURCE, n=1):
        for _ in range(n):
            self.source.put(b"xr_teleop" + json.dumps({"upper_body_position": [float(x) for x in upper]}).encode())

    def upper_sent(self):
        with self.lock:
            msgs = [unpack_bridge_message(m, topic="planner") for m in self.sent if m.startswith(b"planner")]
        return np.array([m["upper_body_position"] for m in msgs if "upper_body_position" in m])

    def planner_sent(self):
        with self.lock:
            return [unpack_bridge_message(m, topic="planner") for m in self.sent if m.startswith(b"planner")]


class _Sock:
    def __init__(self, ctx):
        self.ctx, self.q, self.timeout = ctx, None, 1.0

    def setsockopt_string(self, *_):
        pass

    def setsockopt(self, opt, value):
        if opt == _FakeZmq.RCVTIMEO:
            self.timeout = max(value / 1000.0, 0.001)

    def connect(self, endpoint):
        if endpoint.endswith(":5560"):
            self.q = self.ctx.source
        else:  # every feedback SUB gets its own copy of what is published after it connected, like ZMQ
            self.q = queue.Queue()
            with self.ctx.lock:
                self.ctx.feedback_subs.append(self.q)

    def bind(self, _):
        pass

    def send(self, message):
        with self.ctx.lock:
            self.ctx.sent.append(message)

    def recv(self, flags=0):
        try:
            raw = self.q.get_nowait() if flags else self.q.get(timeout=self.timeout)
        except queue.Empty as e:
            raise _Again() from e
        if raw == b"STOP":
            raise _Stop()
        return raw

    def close(self, linger=0):
        pass


class _FakeZmq:
    PUB, SUB, RCVTIMEO, SUBSCRIBE, NOBLOCK = 1, 2, 3, 4, 5
    Again = _Again


def _start(monkeypatch, seed_from, start_control=False):
    ctx = _Ctx()
    _FakeZmq.Context = type("C", (), {"instance": staticmethod(lambda: ctx)})
    monkeypatch.setitem(sys.modules, "zmq", _FakeZmq)
    args = bridge.build_arg_parser().parse_args(
        ["--source", "zmq-json", "--max-joint-step", str(STEP), "--seed-limiter-from", seed_from,
         "--feedback-prime-timeout-s", "0.05", "--pub-warmup-s", "0.01", "--source-timeout-s", "0.02",
         "--start-command-interval-s", "0.05", "--start-command-repeat-s", "0.2"]
        + (["--start-control"] if start_control else [])
    )  # fmt: skip
    def run():
        try:
            bridge._send_zmq_json_loop(args)
        except BaseException as e:  # noqa: BLE001 - handed to the test thread
            ctx.exit = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    for _ in range(10):  # what the bridge sees at startup (the measured prime window)
        ctx.feedback()
        time.sleep(0.01)
    time.sleep(0.25)  # past the prime window and, with --start-control, past the start repeats
    return ctx, t


def _stop(ctx, t):
    ctx.source.put(b"STOP")
    t.join(timeout=2.0)
    assert not t.is_alive() and isinstance(ctx.exit, _Stop), getattr(ctx, "exit", None)


def _wait_sent(ctx, n, timeout=2.0):
    deadline = time.monotonic() + timeout
    while len(ctx.upper_sent()) < n and time.monotonic() < deadline:
        time.sleep(0.01)
    return ctx.upper_sent()


def test_reference_mode_ramps_from_the_reference_seen_at_the_first_frame(monkeypatch):
    ctx, t = _start(monkeypatch, "reference", start_control=True)
    # Start messages went out before any live frame: none of them carries an upper body (deploy keeps body_q_target).
    assert ctx.planner_sent() and all("upper_body_position" not in m for m in ctx.planner_sent())
    ref_now = REF + 0.01  # the reference moved since bridge start: the seed must be this one
    ctx.feedback(ref=ref_now)
    time.sleep(0.05)
    ctx.frame(n=10)
    q = _wait_sent(ctx, 10)
    _stop(ctx, t)
    assert len(q) == 10
    np.testing.assert_allclose(q[0], ref_now + np.clip(SOURCE - ref_now, -STEP, STEP), atol=1e-6)
    assert np.abs(q[0] - ref_now).max() <= STEP + 1e-6
    assert np.abs(np.diff(q, axis=0)).max() <= STEP + 1e-6
    np.testing.assert_allclose(q[-1], SOURCE, atol=1e-6)  # 0.26 rad covered in 6 frames, then tracking


def test_reference_mode_reseeds_after_a_gap_longer_than_the_deploy_timeout(monkeypatch):
    monkeypatch.setattr(bridge, "DEPLOY_PLANNER_TIMEOUT_S", 0.2)
    ctx, t = _start(monkeypatch, "reference")
    ctx.feedback()
    time.sleep(0.05)
    ctx.frame(n=8)
    assert len(_wait_sent(ctx, 8)) == 8
    time.sleep(0.3)  # the deploy has fallen back to body_q_target by now
    ref2 = REF - 0.1
    ctx.feedback(ref=ref2)
    time.sleep(0.05)
    ctx.frame()
    q = _wait_sent(ctx, 9)
    _stop(ctx, t)
    np.testing.assert_allclose(q[8], ref2 + np.clip(SOURCE - ref2, -STEP, STEP), atol=1e-6)


def test_measured_mode_is_unchanged_and_seeds_from_the_measured_pose(monkeypatch):
    assert bridge.build_arg_parser().parse_args([]).seed_limiter_from == "measured"
    ctx, t = _start(monkeypatch, "measured")
    ctx.feedback(ref=REF - 0.3)  # a later reference is ignored
    time.sleep(0.05)
    ctx.frame(upper=MEAS + 0.2, n=3)
    q = _wait_sent(ctx, 3)
    _stop(ctx, t)
    # Seeded once from the measured pose at startup, then step-limited.
    np.testing.assert_allclose(q, MEAS + STEP * np.arange(1, 4)[:, None], atol=1e-6)


@pytest.mark.parametrize("bad", ["missing", "nan"])
def test_reference_mode_without_a_finite_reference_publishes_nothing(monkeypatch, bad):
    ctx, t = _start(monkeypatch, "reference")
    if bad == "missing":
        ctx.feedback(with_ref=False)
    else:
        ref = REF.copy()
        ref[3] = np.nan
        ctx.feedback(ref=ref)
    time.sleep(0.05)
    ctx.frame(n=5)
    time.sleep(0.3)
    _stop(ctx, t)
    assert len(ctx.upper_sent()) == 0  # waits; never falls back to the measured pose
