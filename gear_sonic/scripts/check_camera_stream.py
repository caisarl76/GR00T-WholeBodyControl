"""Check a live camera stream: image sizes against the published intrinsics.

Reads frames through ``ComposedCameraClientSensor.read()`` (the same path the
data exporter and VLA inference use) and prints one PASS/FAIL line per check.
The exit code is 0 only when every check passes.

Usage (camera server already running). Run it as a module from the root of the
checkout you want to test. ``python gear_sonic/scripts/check_camera_stream.py``
can import ``gear_sonic`` from another checkout that is installed in the venv:
    python -m gear_sonic.scripts.check_camera_stream --camera-host 192.168.0.223 \
        --depth --ir --expect-color 1280x720 --expect-ir 640x480
The first output line shows which ``gear_sonic`` was loaded.

Rules:
    color  <mount>        must be H x W x 3.
    depth  <mount>_depth  is aligned to color: same size as color, and the same
                          width/height as the ``<mount>`` (color) intrinsics.
    IR     <mount>_ir     is not aligned: same width/height as the
                          ``<mount>_ir`` intrinsics.
Every requested stream must also deliver a newer timestamp within the timeout.
A missing image, a missing intrinsics entry, a missing timestamp, or a stream that
does not advance is a FAIL.
"""

from dataclasses import dataclass
import sys
import time
from typing import Any, Optional

import tyro

Check = tuple[bool, str]  # (passed, one printed line)


@dataclass
class CheckCameraStreamConfig:
    camera_host: str = "localhost"
    """Camera server hostname."""

    camera_port: int = 5555
    """Camera server port."""

    mount: str = "ego_view"
    """Camera mount position to check."""

    depth: bool = False
    """Require the aligned depth stream and the color intrinsics."""

    ir: bool = False
    """Require the IR stream and its intrinsics."""

    expect_color: Optional[str] = None
    """Expected color size as WxH, for example 1280x720."""

    expect_ir: Optional[str] = None
    """Expected IR size as WxH, for example 640x480. Turns the IR check on."""

    timeout: float = 10.0
    """Seconds to wait for each new frame."""


def parse_size(text: str) -> tuple[int, int]:
    """'1280x720' -> (1280, 720)."""
    width, height = text.lower().split("x")
    return int(width), int(height)


def _size(image) -> tuple[int, int]:
    return int(image.shape[1]), int(image.shape[0])


def _fmt(size: tuple[int, int] | None) -> str:
    return "missing" if size is None else f"{size[0]}x{size[1]}"


def _intrinsics_size(intrinsics: dict, key: str) -> tuple[int, int] | None:
    entry = intrinsics.get(key)
    if not entry or "width" not in entry or "height" not in entry:
        return None
    return int(entry["width"]), int(entry["height"])


def _line(name: str, actual, reference_label: str, reference) -> Check:
    passed = actual is not None and reference is not None and actual == reference
    verdict = "PASS" if passed else "FAIL"
    return passed, f"{verdict}  {name:<16} image {_fmt(actual):<10} {reference_label} {_fmt(reference)}"


def check_message(
    message: dict[str, Any],
    mount: str,
    require_depth: bool,
    require_ir: bool,
    expect_color: tuple[int, int] | None = None,
    expect_ir: tuple[int, int] | None = None,
) -> list[Check]:
    """Compare each stream's image size with its reference size."""
    images = message.get("images") or {}
    intrinsics = message.get("intrinsics") or {}
    checks: list[Check] = []

    color = images.get(mount)
    color_size = _size(color) if color is not None else None
    if color is None or color.ndim != 3 or color.shape[2] != 3:
        shape = None if color is None else tuple(color.shape)
        checks.append((False, f"FAIL  {mount:<16} color image missing or not HxWx3 (shape {shape})"))
    else:
        checks.append((True, f"PASS  {mount:<16} image {_fmt(color_size):<10} HxWx3 color"))
    if expect_color is not None:
        checks.append(_line(mount, color_size, "expected", expect_color))

    if require_depth:
        name = f"{mount}_depth"
        depth = images.get(name)
        depth_size = _size(depth) if depth is not None else None
        checks.append(_line(name, depth_size, "color image", color_size))
        checks.append(_line(name, depth_size, f"intrinsics[{mount}]", _intrinsics_size(intrinsics, mount)))
        is_uint16 = depth is not None and str(depth.dtype) == "uint16"
        dtype = None if depth is None else depth.dtype
        checks.append((is_uint16, f"{'PASS' if is_uint16 else 'FAIL'}  {name:<16} dtype {dtype} (uint16 needed)"))
        has_scale = "depth_scale" in (intrinsics.get(mount) or {})
        checks.append(
            (has_scale, f"{'PASS' if has_scale else 'FAIL'}  {name:<16} depth_scale in intrinsics[{mount}]")
        )

    if require_ir:
        name = f"{mount}_ir"
        ir = images.get(name)
        ir_size = _size(ir) if ir is not None else None
        checks.append(_line(name, ir_size, f"intrinsics[{name}]", _intrinsics_size(intrinsics, name)))
        if expect_ir is not None:
            checks.append(_line(name, ir_size, "expected", expect_ir))

    return checks


def required_streams(mount: str, require_depth: bool, require_ir: bool) -> list[str]:
    streams = [mount]
    if require_depth:
        streams.append(f"{mount}_depth")
    if require_ir:
        streams.append(f"{mount}_ir")
    return streams


def wait_for_new_frame(client, streams, after: dict | None, timeout: float, sleep=time.sleep):
    """Wait for a message in which every stream in ``streams`` has a newer timestamp.

    ``after`` maps stream -> earlier timestamp; None accepts the first message.
    Returns ``(message, stalled)``: the message or None, and the streams that were
    missing or did not advance in the last message seen.
    """
    deadline = time.monotonic() + timeout
    stalled = list(streams)
    while time.monotonic() < deadline:
        message = client.read(blocking=False)
        if message and message.get("images"):
            if after is None:
                return message, []
            stamps = message.get("timestamps") or {}
            stalled = [
                name
                for name in streams
                if stamps.get(name) is None or after.get(name) is None or stamps[name] <= after[name]
            ]
            if not stalled:
                return message, []
        sleep(0.02)
    return None, stalled


def run(client, config: CheckCameraStreamConfig) -> bool:
    # An expected IR size is a request to check IR: it must not pass with no IR stream.
    require_ir = config.ir or config.expect_ir is not None
    streams = required_streams(config.mount, config.depth, require_ir)
    first, _ = wait_for_new_frame(client, streams, None, config.timeout)
    if first is None:
        print(f"FAIL  no frame from {config.camera_host}:{config.camera_port} in {config.timeout:.0f}s")
        return False
    stamps = first.get("timestamps") or {}
    missing = [name for name in streams if stamps.get(name) is None]
    if missing:
        for name in missing:
            print(f"FAIL  {name:<16} no timestamp; streams present: {sorted(first.get('images', {}))}")
        print("RESULT: FAIL")
        return False
    # Each requested stream must advance: one live stream must not hide a stalled one.
    message, stalled = wait_for_new_frame(client, streams, stamps, config.timeout)
    if message is None:
        for name in stalled:
            print(f"FAIL  {name:<16} no NEW frame in {config.timeout:.0f}s (stream is stalled)")
        print("RESULT: FAIL")
        return False
    for name in streams:
        print(f"PASS  {name:<16} new frame, {message['timestamps'][name] - stamps[name]:.3f}s after the first")

    checks = check_message(
        message,
        config.mount,
        config.depth,
        require_ir,
        parse_size(config.expect_color) if config.expect_color else None,
        parse_size(config.expect_ir) if config.expect_ir else None,
    )
    for _, line in checks:
        print(line)
    passed = all(ok for ok, _ in checks)
    print("RESULT: PASS" if passed else "RESULT: FAIL")
    return passed


def main(config: CheckCameraStreamConfig) -> int:
    from gear_sonic.camera import sensor_server
    from gear_sonic.camera.composed_camera import ComposedCameraClientSensor

    print(f"INFO  gear_sonic loaded from {sensor_server.__file__}")
    client = ComposedCameraClientSensor(server_ip=config.camera_host, port=config.camera_port)
    try:
        return 0 if run(client, config) else 1
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main(tyro.cli(CheckCameraStreamConfig)))
