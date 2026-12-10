import importlib.util
from pathlib import Path
import sys
from unittest import mock

import msgpack
import msgpack_numpy as m
import numpy as np

from gear_sonic.camera.sensor_server import ImageMessageSchema

INTR = {
    "fx": 600.0,
    "fy": 600.0,
    "ppx": 320.0,
    "ppy": 240.0,
    "width": 640,
    "height": 480,
    "depth_scale": 0.001,
}


def test_intrinsics_survive_serialization():
    msg = ImageMessageSchema(
        timestamps={"ego_view": 1.0},
        images={"ego_view": np.zeros((4, 4, 3), np.uint8)},
        intrinsics={"ego_view": INTR},
    )
    out = ImageMessageSchema.deserialize(msg.serialize())
    assert out.intrinsics["ego_view"]["fx"] == 600.0


def test_no_intrinsics_key_on_wire_without_depth():
    msg = ImageMessageSchema(timestamps={}, images={"ego_view": np.zeros((4, 4, 3), np.uint8)})
    assert "intrinsics" not in msg.serialize()


def test_uint16_depth_is_lossless_over_msgpack():
    depth = np.full((4, 4), 1500, np.uint16)
    schema = ImageMessageSchema(timestamps={}, images={"ego_view_depth": depth})
    wire = msgpack.packb(schema.serialize(), use_bin_type=True)
    out = ImageMessageSchema.deserialize(msgpack.unpackb(wire, object_hook=m.decode))
    assert out.images["ego_view_depth"].dtype == np.uint16
    assert (out.images["ego_view_depth"] == 1500).all()


def test_uint8_ir_round_trips_as_jpeg():
    ir = np.tile(np.arange(0, 256, 16, dtype=np.uint8), (8, 1))
    schema = ImageMessageSchema(timestamps={}, images={"ego_view_ir": ir})
    wire = msgpack.packb(schema.serialize(), use_bin_type=True)
    out = ImageMessageSchema.deserialize(msgpack.unpackb(wire, object_hook=m.decode))
    # Decoded with IMREAD_COLOR: grayscale comes back replicated across 3 channels.
    assert out.images["ego_view_ir"].shape == (8, 16, 3)
    assert np.abs(out.images["ego_view_ir"][..., 0].astype(int) - ir).max() <= 8


def test_client_read_keeps_ir_intrinsics(monkeypatch):
    from gear_sonic.camera.composed_camera import ComposedCameraClientSensor

    ir_intr = {"fx": 380.0, "fy": 380.0, "ppx": 320.0, "ppy": 240.0, "width": 640, "height": 480}
    schema = ImageMessageSchema(
        timestamps={"ego_view": 1.0, "ego_view_ir": 1.0},
        images={
            "ego_view": np.zeros((4, 4, 3), np.uint8),
            "ego_view_ir": np.zeros((4, 4), np.uint8),
        },
        intrinsics={"ego_view_ir": ir_intr},
    )
    wire = msgpack.unpackb(
        msgpack.packb(schema.serialize(), use_bin_type=True), object_hook=m.decode
    )
    monkeypatch.setattr(ComposedCameraClientSensor, "start_client", lambda *a, **k: None)
    monkeypatch.setattr(
        ComposedCameraClientSensor, "receive_message_nonblocking", lambda *a, **k: wire
    )
    out = ComposedCameraClientSensor().read()
    assert out["intrinsics"]["ego_view_ir"] == ir_intr
    assert set(out["images"]) == {"ego_view", "ego_view_ir"}


def test_client_read_has_no_intrinsics_key_without_intrinsics():
    msg = ImageMessageSchema(timestamps={}, images={"ego_view": np.zeros((4, 4, 3), np.uint8)})
    assert set(msg.asdict()) == {"timestamps", "images"}


def test_realsense_specs_follow_alignment_when_resolutions_differ(monkeypatch):
    # No camera needed: only the declared shapes are checked.
    # Load the driver under a test-only name so the mocked SDK never reaches the
    # real import cache (sys.modules["gear_sonic.camera.drivers.realsense"]).
    import gear_sonic.camera.drivers as drivers

    canonical = "gear_sonic.camera.drivers.realsense"
    cached_before = sys.modules.get(canonical)
    monkeypatch.setitem(sys.modules, "pyrealsense2", mock.MagicMock())
    spec = importlib.util.spec_from_file_location(
        "_realsense_under_test", Path(drivers.__file__).with_name("realsense.py")
    )
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    assert sys.modules.get(canonical) is cached_before
    assert "_realsense_under_test" not in sys.modules
    RealSenseConfig, RealSenseSensor = driver.RealSenseConfig, driver.RealSenseSensor

    config = RealSenseConfig()
    config.color_image_dim = (1280, 720)
    config.depth_image_dim = (640, 480)
    config.enable_depth = True
    config.enable_ir = True
    sensor = RealSenseSensor.__new__(RealSenseSensor)
    sensor._realsense_config = config

    specs = sensor._image_specs()
    assert specs["color_image"] == ((720, 1280, 3), np.uint8)
    assert specs["depth_image"] == ((720, 1280, 1), np.uint16)  # aligned to color
    assert specs["ir_image"] == ((480, 640), np.uint8)  # raw IR stream size

    config.enable_ir = False
    assert "ir_image" not in sensor._image_specs()


def test_mocked_realsense_sdk_does_not_leak():
    # Runs after the test above: neither the mock SDK nor a driver bound to it may remain.
    assert not isinstance(sys.modules.get("pyrealsense2"), mock.MagicMock)
    cached = sys.modules.get("gear_sonic.camera.drivers.realsense")
    assert cached is None or not isinstance(cached.rs, mock.MagicMock)
