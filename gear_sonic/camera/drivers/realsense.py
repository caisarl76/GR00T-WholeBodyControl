"""Intel RealSense camera driver.

Requires the ``pyrealsense2`` SDK — install with::

    pip install pyrealsense2

See https://github.com/IntelRealSense/librealsense for hardware-specific instructions.
"""

import time
from typing import Any

import numpy as np

try:
    import gymnasium as gym
except ImportError:
    gym = None  # type: ignore[assignment]

import pyrealsense2 as rs

from gear_sonic.camera.sensor import Sensor
from gear_sonic.camera.sensor_server import (
    CameraMountPosition,
    ImageMessageSchema,
    SensorServer,
)


class RealSenseConfig:
    """Configuration for the RealSense camera."""

    depth_image_dim: tuple[int, int] = (640, 480)
    color_image_dim: tuple[int, int] = (640, 480)
    fps: int = 15
    enable_depth: bool = False
    # Left IR imager at depth_image_dim, unaligned: keeps the stereo module's full ~89 deg 16:9 view.
    enable_ir: bool = False
    mount_position: str = CameraMountPosition.EGO_VIEW.value


class RealSenseSensor(Sensor, SensorServer):
    """Sensor for Intel RealSense depth cameras."""

    def __init__(
        self,
        run_as_server: bool = False,
        port: int = 5555,
        config: RealSenseConfig = RealSenseConfig(),
        id: int = 0,
        device_id: str | None = None,
        mount_position: str = CameraMountPosition.EGO_VIEW.value,
    ):
        devices = rs.context().query_devices()
        if len(devices) == 0:
            raise RuntimeError("No RealSense devices found")

        for device in devices:
            print(f"Device: {device.get_info(rs.camera_info.name)}")
            print(f"    Serial number: {device.get_info(rs.camera_info.serial_number)}")
            print(f"    Firmware version: {device.get_info(rs.camera_info.firmware_version)}")

        self.pipeline = rs.pipeline()
        self.config = rs.config()
        devices = sorted(devices, key=lambda x: x.get_info(rs.camera_info.serial_number))
        selected_device = None
        if device_id is not None:
            for device in devices:
                if device.get_info(rs.camera_info.serial_number) == str(device_id):
                    selected_device = device
                    break
            if selected_device is None:
                raise RuntimeError(f"RealSense device with serial {device_id} not found")
        else:
            selected_device = devices[id]

        selected_serial = selected_device.get_info(rs.camera_info.serial_number)
        self.config.enable_device(selected_serial)

        try:
            self.config.enable_stream(
                rs.stream.color,
                config.color_image_dim[0],
                config.color_image_dim[1],
                rs.format.rgb8,
                config.fps,
            )
            if config.enable_depth:
                self.config.enable_stream(
                    rs.stream.depth,
                    config.depth_image_dim[0],
                    config.depth_image_dim[1],
                    rs.format.z16,
                    config.fps,
                )
            if config.enable_ir:
                self.config.enable_stream(
                    rs.stream.infrared,
                    1,
                    config.depth_image_dim[0],
                    config.depth_image_dim[1],
                    rs.format.y8,
                    config.fps,
                )
            profile = self.pipeline.start(self.config)
            self._intrinsics = {}
            if config.enable_ir:
                ir_intr = (
                    profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile().get_intrinsics()
                )
                self._intrinsics[f"{mount_position}_ir"] = {
                    "fx": float(ir_intr.fx),
                    "fy": float(ir_intr.fy),
                    "ppx": float(ir_intr.ppx),
                    "ppy": float(ir_intr.ppy),
                    "width": int(ir_intr.width),
                    "height": int(ir_intr.height),
                }
            if config.enable_depth:
                self._align = rs.align(rs.stream.color)
                color_intr = (
                    profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
                )
                self._intrinsics[mount_position] = {
                    "fx": float(color_intr.fx),
                    "fy": float(color_intr.fy),
                    "ppx": float(color_intr.ppx),
                    "ppy": float(color_intr.ppy),
                    "width": int(color_intr.width),
                    "height": int(color_intr.height),
                    "depth_scale": float(
                        profile.get_device().first_depth_sensor().get_depth_scale()
                    ),
                }
        except Exception as e:
            raise RuntimeError(f"Failed to start RealSense pipeline: {e}")

        self._realsense_config = config
        self._run_as_server = run_as_server
        self.mount_position = mount_position
        if self._run_as_server:
            self.start_server(port)
        print(
            f"Done initializing RealSense sensor: "
            f"{selected_serial} (fps={config.fps}, depth={config.enable_depth}, ir={config.enable_ir})"
        )

    def read(self) -> dict[str, Any] | None:
        try:
            frames = self.pipeline.wait_for_frames()
        except Exception as e:
            print(f"ERROR! Failed to wait for frames: {e}")
            return None

        # Take IR before alignment: align reprojects onto the color view.
        ir_frame = frames.get_infrared_frame(1) if self._realsense_config.enable_ir else None
        if self._realsense_config.enable_ir and not ir_frame:
            print("WARNING! No IR frame")
            return None
        if self._realsense_config.enable_depth:
            frames = self._align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame() if self._realsense_config.enable_depth else None

        if not color_frame:
            print("WARNING! No color frame")
            return None
        if self._realsense_config.enable_depth and not depth_frame:
            print("WARNING! No depth frame")
            return None

        try:
            color_image = np.asanyarray(color_frame.get_data())
            depth_image = (
                np.asanyarray(depth_frame.get_data())
                if self._realsense_config.enable_depth
                else None
            )
        except Exception as e:
            print(f"ERROR! Failed to convert frames to numpy arrays: {e}")
            return None

        if color_image.size == 0:
            print("WARNING! Empty color image")
            return None
        if self._realsense_config.enable_depth and (depth_image is None or depth_image.size == 0):
            print("WARNING! Empty depth image")
            return None

        current_time = time.time()
        timestamps = {
            self.mount_position: current_time,
        }
        images = {
            self.mount_position: color_image,
        }
        if self._realsense_config.enable_depth:
            timestamps[f"{self.mount_position}_depth"] = current_time
            images[f"{self.mount_position}_depth"] = depth_image
        if ir_frame:
            timestamps[f"{self.mount_position}_ir"] = current_time
            images[f"{self.mount_position}_ir"] = np.asanyarray(ir_frame.get_data()).copy()
        if self._intrinsics:
            return {"timestamps": timestamps, "images": images, "intrinsics": self._intrinsics}
        return {"timestamps": timestamps, "images": images}

    def serialize(self, data: dict[str, Any]) -> dict[str, Any]:
        serialized_msg = ImageMessageSchema(
            timestamps=data["timestamps"],
            images=data["images"],
            intrinsics=data.get("intrinsics", {}),
        )
        return serialized_msg.serialize()

    def _image_specs(self) -> dict[str, tuple[tuple[int, ...], type]]:
        """Shape and dtype of each image ``read()`` returns, keyed by observation name."""
        color_w, color_h = self._realsense_config.color_image_dim
        depth_w, depth_h = self._realsense_config.depth_image_dim
        specs: dict[str, tuple[tuple[int, ...], type]] = {
            "color_image": ((color_h, color_w, 3), np.uint8),
            # Depth is aligned to the color stream, so it has the color resolution.
            "depth_image": ((color_h, color_w, 1), np.uint16),
        }
        if self._realsense_config.enable_ir:
            # IR is not aligned: it keeps the depth/IR stream resolution.
            specs["ir_image"] = ((depth_h, depth_w), np.uint8)
        return specs

    def observation_space(self):
        if gym is None:
            return None
        return gym.spaces.Dict(
            {
                name: gym.spaces.Box(low=0, high=255, shape=shape, dtype=dtype)
                for name, (shape, dtype) in self._image_specs().items()
            }
        )

    def close(self):
        if self._run_as_server:
            self.stop_server()
        self.pipeline.stop()

    def run_server(self):
        if not self._run_as_server:
            raise ValueError("run_as_server must be True to call run_server()")
        while True:
            read_result = self.read()
            if read_result is None:
                continue
            self.send_message({self.mount_position: self.serialize(read_result)})
