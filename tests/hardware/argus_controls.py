"""Measure Argus source cadence and optional sensor metadata on Jetson."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from statistics import median
from threading import Event
from typing import Any

from imx_camera_toolkit import Camera

Reading = tuple[int, float]
Reader = Callable[[Any], Reading | None]


def source_for(camera: Camera, sensor: int, mode: int) -> Any:
    """Check the active source and negotiated output before a live write."""
    backend = camera._backend
    assert backend is not None
    source = backend.argus_source
    assert source is not None
    assert source.get_property("sensor-id") == sensor
    assert source.get_property("sensor-mode") == mode
    caps = source.get_static_pad("src").get_current_caps()
    assert caps is not None
    print("source", sensor, mode, caps.to_string(), flush=True)
    structure = caps.get_structure(0)
    assert structure.get_int("width") == (True, 1280)
    assert structure.get_int("height") == (True, 720)
    ok, numerator, denominator = structure.get_fraction("framerate")
    assert ok and denominator > 0 and numerator == 30 * denominator
    return source


def observe(source: Any, phase: str, reader: Reader | None) -> list[Reading]:
    """Discard 30 buffers and sample 30 fresh source frames within five seconds."""
    from imx_camera_toolkit._internal.camera.backends.gstreamer import Gst

    assert Gst is not None
    pad = source.get_static_pad("src")
    done = Event()
    timestamps: list[int] = []
    readings: list[Reading] = []
    errors: list[Exception] = []

    def collect(pad: Any, info: Any) -> Any:
        """Copy only timestamps and scalar metadata while the buffer is valid."""
        if not done.is_set():
            try:
                buffer = info.get_buffer()
                if buffer.pts == Gst.CLOCK_TIME_NONE:
                    raise ValueError("Missing source PTS")
                timestamps.append(int(buffer.pts))
                if len(timestamps) > 30 and reader is not None:
                    reading = reader(buffer)
                    if reading is not None:
                        exposure, gain = reading
                        if (
                            type(exposure) is not int
                            or exposure <= 0
                            or type(gain) not in (int, float)
                            or not math.isfinite(gain)
                            or gain <= 0
                        ):
                            raise ValueError("Invalid sensor metadata")
                        readings.append((exposure, gain))
                if len(timestamps) == 60:
                    done.set()
            except Exception as error:
                errors.append(error)
                done.set()
        return Gst.PadProbeReturn.OK

    print(phase, time.monotonic_ns(), flush=True)
    probe = pad.add_probe(Gst.PadProbeType.BUFFER, collect)
    try:
        assert done.wait(5), "Timed out waiting for Argus source frames"
    finally:
        pad.remove_probe(probe)
    if errors:
        raise errors[0]
    assert all(b > a for a, b in zip(timestamps[:-1], timestamps[1:], strict=True))
    fps = 29e9 / (timestamps[-1] - timestamps[30])
    print(phase, "source FPS", fps, "metadata frames", len(readings), flush=True)
    assert 27 <= fps <= 33
    return readings


def verify_effective(
    before: list[Reading],
    fixed: list[Reading],
    reopened: list[Reading],
    relit: list[Reading],
    target: Reading,
    tolerance: Reading,
) -> None:
    """Require settled fixed samples and distinguishable automatic operation."""
    exposure, gain = target
    ns, linear = tolerance
    if not (0 <= ns < exposure and 0 <= linear < gain):
        raise ValueError("Invalid quantization bounds")

    def matches(sample: Reading) -> bool:
        return abs(sample[0] - exposure) <= ns and abs(sample[1] - gain) <= linear

    assert len(before) == len(fixed) == len(reopened) == len(relit) == 30
    assert all(map(matches, fixed)), "Fixed controls did not persist"
    for automatic in (before, reopened):
        assert any(
            abs(sample[0] - exposure) > ns for sample in automatic
        ), "Exposure indistinguishable from fixed"
        assert any(
            abs(sample[1] - gain) > linear for sample in automatic
        ), "Gain indistinguishable from fixed"
    assert (
        abs(median(x[0] for x in reopened) - median(x[0] for x in relit)) > ns
        or abs(median(x[1] for x in reopened) - median(x[1] for x in relit)) > linear
    ), "No automatic response to the illumination change"
