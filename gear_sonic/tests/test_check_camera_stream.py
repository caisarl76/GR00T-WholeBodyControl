import threading
import time

import msgpack
import numpy as np
import zmq

from gear_sonic.camera.sensor_server import ImageMessageSchema
from gear_sonic.scripts.check_camera_stream import (
    CheckCameraStreamConfig,
    check_message,
    main,
    parse_size,
    wait_for_new_frame,
)

COLOR_INTR = {"fx": 1.0, "fy": 1.0, "ppx": 1.0, "ppy": 1.0, "width": 1280, "height": 720,
              "depth_scale": 0.001}
IR_INTR = {"fx": 1.0, "fy": 1.0, "ppx": 1.0, "ppy": 1.0, "width": 640, "height": 480}


def _message(depth_shape=(720, 1280), ir_shape=(480, 640), intrinsics=None, stamp=1.0):
    return {
        "timestamps": {"ego_view": stamp},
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


def test_wait_for_new_frame_needs_a_newer_timestamp():
    stale = _message(stamp=1.0)
    assert wait_for_new_frame(_FakeClient([stale, stale]), "ego_view", 1.0, 0.1) is None
    assert wait_for_new_frame(_FakeClient([]), "ego_view", None, 0.05) is None
    fresh = _message(stamp=2.0)
    assert wait_for_new_frame(_FakeClient([stale, fresh]), "ego_view", 1.0, 1.0) is fresh


def _serve(port_holder, stop, intrinsics):
    """Publish frames the way the camera server does (msgpack over ZMQ PUB)."""
    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    port_holder.append(socket.bind_to_random_port("tcp://127.0.0.1"))
    while not stop.is_set():
        schema = ImageMessageSchema(
            timestamps={"ego_view": time.time()},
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


def _run_main_against_server(intrinsics, **overrides):
    port, stop = [], threading.Event()
    thread = threading.Thread(target=_serve, args=(port, stop, intrinsics), daemon=True)
    thread.start()
    while not port:
        time.sleep(0.01)
    try:
        config = CheckCameraStreamConfig(
            camera_host="127.0.0.1", camera_port=port[0], depth=True, ir=True,
            expect_color="1280x720", expect_ir="640x480", timeout=5.0, **overrides,
        )
        return main(config)
    finally:
        stop.set()
        thread.join(timeout=2)


def test_end_to_end_over_zmq_passes(capsys):
    assert _run_main_against_server({"ego_view": COLOR_INTR, "ego_view_ir": IR_INTR}) == 0
    assert "RESULT: PASS" in capsys.readouterr().out


def test_end_to_end_fails_when_server_sends_no_ir_intrinsics(capsys):
    assert _run_main_against_server({"ego_view": COLOR_INTR}) == 1
    assert "intrinsics[ego_view_ir] missing" in capsys.readouterr().out


def test_end_to_end_times_out_without_server(capsys):
    config = CheckCameraStreamConfig(camera_host="127.0.0.1", camera_port=1, timeout=0.3)
    assert main(config) == 1
    assert "no frame" in capsys.readouterr().out
