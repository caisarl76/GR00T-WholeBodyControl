import queue
import threading
import time

import msgpack
import numpy as np
import pytest
import zmq

from gear_sonic.camera.sensor_server import ImageMessageSchema
from gear_sonic.scripts.check_camera_stream import (
    CheckCameraStreamConfig,
    check_message,
    main,
    parse_size,
    run,
    wait_for_new_frame,
)

COLOR_INTR = {"fx": 1.0, "fy": 1.0, "ppx": 1.0, "ppy": 1.0, "width": 1280, "height": 720,
              "depth_scale": 0.001}
IR_INTR = {"fx": 1.0, "fy": 1.0, "ppx": 1.0, "ppy": 1.0, "width": 640, "height": 480}


def _message(depth_shape=(720, 1280), ir_shape=(480, 640), intrinsics=None, stamp=1.0,
             depth_stamp="same", ir_stamp="same"):
    timestamps = {"ego_view": stamp}
    for name, value in (("ego_view_depth", depth_stamp), ("ego_view_ir", ir_stamp)):
        if value is not None:
            timestamps[name] = stamp if value == "same" else value
    return {
        "timestamps": timestamps,
        "images": {
            "ego_view": np.zeros((720, 1280, 3), np.uint8),
            "ego_view_depth": np.zeros(depth_shape, np.uint16),
            "ego_view_ir": np.zeros(ir_shape, np.uint8),
        },
        "intrinsics": {"ego_view": COLOR_INTR, "ego_view_ir": IR_INTR}
        if intrinsics is None
        else intrinsics,
    }


def _failed(checks):
    return [line for ok, line in checks if not ok]


def test_mixed_resolutions_pass():
    checks = check_message(_message(), "ego_view", True, True, (1280, 720), (640, 480))
    assert _failed(checks) == []
    assert len(checks) == 8


def test_unaligned_depth_fails():
    failed = _failed(check_message(_message(depth_shape=(480, 640)), "ego_view", True, False))
    assert len(failed) == 2 and all("ego_view_depth" in line for line in failed)


def test_ir_size_differs_from_its_intrinsics_fails():
    failed = _failed(check_message(_message(ir_shape=(720, 1280)), "ego_view", False, True))
    assert len(failed) == 1 and "intrinsics[ego_view_ir]" in failed[0]


def test_missing_intrinsics_fails():
    failed = _failed(check_message(_message(intrinsics={}), "ego_view", True, True))
    assert any("intrinsics[ego_view] missing" in line for line in failed)
    assert any("intrinsics[ego_view_ir] missing" in line for line in failed)


def test_missing_required_images_fail():
    message = {"timestamps": {}, "images": {"ego_view": np.zeros((4, 4, 3), np.uint8)}}
    assert _failed(check_message(message, "ego_view", False, False)) == []
    assert len(_failed(check_message(message, "ego_view", True, True))) == 5


def test_wrong_expected_size_fails():
    assert len(_failed(check_message(_message(), "ego_view", False, False, (640, 480)))) == 1
    assert parse_size("1280X720") == (1280, 720)


class _FakeClient:
    def __init__(self, messages):
        self._messages = list(messages)

    def read(self, blocking=False):
        return self._messages.pop(0) if self._messages else None


ALL = ["ego_view", "ego_view_depth", "ego_view_ir"]


def _config(**overrides):
    return CheckCameraStreamConfig(depth=True, ir=True, timeout=0.2, **overrides)


def test_wait_for_new_frame_needs_a_newer_timestamp():
    stale = _message(stamp=1.0)
    after = stale["timestamps"]
    assert wait_for_new_frame(_FakeClient([stale, stale]), ALL, after, 0.1) == (None, ALL)
    assert wait_for_new_frame(_FakeClient([]), ALL, None, 0.05) == (None, ALL)
    fresh = _message(stamp=2.0)
    assert wait_for_new_frame(_FakeClient([stale, fresh]), ALL, after, 1.0) == (fresh, [])


def test_color_advances_but_ir_is_stalled_fails(capsys):
    frames = [_message(stamp=1.0)] + [_message(stamp=t, ir_stamp=1.0) for t in (2.0, 3.0)]
    assert run(_FakeClient(frames), _config()) is False
    out = capsys.readouterr().out
    assert "ego_view_ir" in out and "stalled" in out and "RESULT: FAIL" in out
    assert "ego_view_depth    no NEW" not in out


def test_color_advances_but_depth_is_stalled_fails(capsys):
    frames = [_message(stamp=1.0)] + [_message(stamp=t, depth_stamp=1.0) for t in (2.0, 3.0)]
    assert run(_FakeClient(frames), _config()) is False
    assert "ego_view_depth" in capsys.readouterr().out


def test_missing_ir_timestamp_fails_even_when_color_advances(capsys):
    frames = [_message(stamp=t, ir_stamp=None) for t in (1.0, 2.0)]
    assert run(_FakeClient(frames), _config()) is False
    assert "ego_view_ir" in capsys.readouterr().out
    # The same frames pass when IR is not requested.
    frames = [_message(stamp=t, ir_stamp=None) for t in (1.0, 2.0)]
    assert run(_FakeClient(frames), CheckCameraStreamConfig(depth=True, timeout=0.2)) is True


def _rgb_only(stamp):
    return {"timestamps": {"ego_view": stamp}, "images": {"ego_view": np.zeros((720, 1280, 3), np.uint8)}}


def test_expect_ir_alone_requires_the_ir_stream(capsys):
    frames = [_rgb_only(1.0), _rgb_only(2.0)]
    config = CheckCameraStreamConfig(expect_ir="1280x720", timeout=0.2)
    assert run(_FakeClient(frames), config) is False
    assert "ego_view_ir" in capsys.readouterr().out
    # Without any IR option the same RGB-only frames pass.
    assert run(_FakeClient([_rgb_only(1.0), _rgb_only(2.0)]), CheckCameraStreamConfig(timeout=0.2))


def test_expect_ir_alone_checks_the_ir_size(capsys):
    frames = [_message(stamp=1.0), _message(stamp=2.0)]
    assert run(_FakeClient(frames), CheckCameraStreamConfig(expect_ir="1280x720", timeout=0.2)) is False
    assert "expected 1280x720" in capsys.readouterr().out
    frames = [_message(stamp=1.0), _message(stamp=2.0)]
    assert run(_FakeClient(frames), CheckCameraStreamConfig(expect_ir="640x480", timeout=0.2)) is True


def test_all_streams_advancing_passes(capsys):
    assert run(_FakeClient([_message(stamp=1.0), _message(stamp=2.0)]), _config()) is True
    assert capsys.readouterr().out.count("new frame") == 3


def _serve(started, stop, intrinsics):
    """Publish frames the way the camera server does (msgpack over ZMQ PUB).

    ``started`` receives the bound port, or the exception that stopped the server.
    """
    try:
        context = zmq.Context()
        socket = context.socket(zmq.PUB)
        started.put(socket.bind_to_random_port("tcp://127.0.0.1"))
    except BaseException as error:  # hand the real cause to the test thread
        started.put(error)
        return
    while not stop.is_set():
        schema = ImageMessageSchema(
            timestamps=dict.fromkeys(("ego_view", "ego_view_depth", "ego_view_ir"), time.time()),
            images={
                "ego_view": np.zeros((720, 1280, 3), np.uint8),
                "ego_view_depth": np.zeros((720, 1280), np.uint16),
                "ego_view_ir": np.zeros((480, 640), np.uint8),
            },
            intrinsics=intrinsics,
        )
        socket.send(msgpack.packb(schema.serialize(), use_bin_type=True))
        time.sleep(0.02)
    socket.close()
    context.term()


def _start_server(intrinsics, serve=_serve, timeout=5.0):
    """Start the test server; raise its error, or time out, instead of waiting forever."""
    started, stop = queue.Queue(), threading.Event()
    thread = threading.Thread(target=serve, args=(started, stop, intrinsics), daemon=True)
    thread.start()
    try:
        port = started.get(timeout=timeout)
    except queue.Empty:
        stop.set()
        raise TimeoutError(f"test camera server did not start in {timeout}s") from None
    if isinstance(port, BaseException):
        raise port
    return port, stop, thread


def _run_main_against_server(intrinsics, **overrides):
    port, stop, thread = _start_server(intrinsics)
    try:
        config = CheckCameraStreamConfig(
            camera_host="127.0.0.1", camera_port=port, depth=True, ir=True,
            expect_color="1280x720", expect_ir="640x480", timeout=5.0, **overrides,
        )
        return main(config)
    finally:
        stop.set()
        thread.join(timeout=2)


def test_server_start_failure_reaches_the_test_instead_of_hanging():
    def broken(started, stop, intrinsics):
        started.put(OSError("bind failed"))

    with pytest.raises(OSError, match="bind failed"):
        _start_server({}, serve=broken)
    with pytest.raises(TimeoutError):
        _start_server({}, serve=lambda *args: None, timeout=0.1)


def test_end_to_end_over_zmq_passes(capsys):
    assert _run_main_against_server({"ego_view": COLOR_INTR, "ego_view_ir": IR_INTR}) == 0
    out = capsys.readouterr().out
    assert "RESULT: PASS" in out
    import gear_sonic.camera.sensor_server as loaded

    assert f"gear_sonic loaded from {loaded.__file__}" in out


def test_end_to_end_fails_when_server_sends_no_ir_intrinsics(capsys):
    assert _run_main_against_server({"ego_view": COLOR_INTR}) == 1
    assert "intrinsics[ego_view_ir] missing" in capsys.readouterr().out


def test_end_to_end_times_out_without_server(capsys):
    config = CheckCameraStreamConfig(camera_host="127.0.0.1", camera_port=1, timeout=0.3)
    assert main(config) == 1
    assert "no frame" in capsys.readouterr().out
