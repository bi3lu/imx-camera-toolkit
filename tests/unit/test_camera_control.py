"""Unit tests for validated Argus control state transitions."""

from __future__ import annotations

import pytest

from imx_camera_toolkit._internal.camera_control.camera_control import (
    CameraCapabilities,
    CameraController,
    SensorMode,
)


def test_controller_builds_manual_controls_and_restores_profile() -> None:
    """Manual exposure/gain must be emitted and profiles restored atomically."""
    controller = CameraController()
    update = controller.update(exposure_us=5_000, gain=2.0, awb_mode="daylight")

    assert 'exposuretimerange="5000000 5000000"' in update.source_properties
    assert 'gainrange="2 2"' in update.source_properties
    assert 'ispdigitalgainrange="1 1"' in update.source_properties
    assert "aelock=false" in update.source_properties
    controller.save_profile("manual")
    controller.set_gain(3.0)
    assert controller.apply_profile("manual").settings.gain == 2.0


def test_controller_selects_declared_native_hdr_mode() -> None:
    """Native HDR must select an explicit declared HDR sensor mode."""
    capabilities = CameraCapabilities(
        source_properties=frozenset({"wbmode", "awblock", "tnr-mode", "sensor-mode"}),
        sensor_modes=(SensorMode(0, hdr=False), SensorMode(1, hdr=True)),
    )
    controller = CameraController(capabilities=capabilities)

    update = controller.set_hdr(True)

    assert update.settings.sensor_mode == 1
    assert update.restart_required


@pytest.mark.parametrize("gain", [float("nan"), float("inf"), 1025.0])
def test_controller_rejects_non_finite_or_absurd_gain(gain: float) -> None:
    """Network-provided numeric controls must stay finite and sensor-bounded."""
    with pytest.raises(ValueError, match="gain"):
        CameraController().set_gain(gain)


@pytest.mark.parametrize(
    "assignment",
    [
        'exposuretimerange="1000 2000"',
        'exposuretimerange="1001 1001"',
        'gainrange="1 2"',
    ],
)
def test_live_controls_require_exact_fixed_ranges(
    assignment: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject ambiguous endpoints and fractional sensor microseconds."""
    from imx_camera_toolkit._internal.camera.controls.v4l2 import V4L2Controls
    from imx_camera_toolkit._internal.camera.errors import CameraReadError

    monkeypatch.setattr(
        V4L2Controls, "set_controls", lambda *_: pytest.fail("unexpected write")
    )
    with pytest.raises(CameraReadError, match="equal endpoints|whole positive"):
        V4L2Controls(0).apply_manual_controls((), (assignment,))


def test_sensor_metadata_requires_persistence_and_auto_response() -> None:
    """Accept quantization boundaries but reject stale or partial evidence."""
    from tests.hardware.argus_controls import verify_effective

    auto = [(8000000, 1.0)] * 30
    relit = [(4000000, 1.0)] * 30
    fixed = [(5000010, 2.0625)] * 30
    target = (5000000, 2.0)
    tolerance = (10, 0.0625)
    verify_effective(auto, fixed, auto, relit, target, tolerance)
    for invalid in (
        fixed[:-1],
        fixed[:-1] + [(5000011, 2.0)],
        fixed[:-1] + [(5000000, 2.07)],
    ):
        with pytest.raises(AssertionError):
            verify_effective(auto, invalid, auto, relit, target, tolerance)
    with pytest.raises(AssertionError, match="automatic response"):
        verify_effective(auto, fixed, auto, auto, target, tolerance)
    with pytest.raises(AssertionError, match="indistinguishable"):
        verify_effective(auto, fixed, fixed, relit, target, tolerance)
    with pytest.raises(ValueError):
        verify_effective(auto, fixed, auto, relit, target, (10, float("nan")))


@pytest.mark.parametrize("bad_pts", [False, True])
def test_source_probe_settles_and_removes_callback(
    monkeypatch: pytest.MonkeyPatch, bad_pts: bool
) -> None:
    """Check buffer selection and unconditional probe removal without JetPack."""
    from collections.abc import Callable
    from types import SimpleNamespace
    from unittest.mock import Mock

    from imx_camera_toolkit._internal.camera.backends import gstreamer
    from tests.hardware.argus_controls import observe

    source = Mock()
    pad = source.get_static_pad.return_value
    monkeypatch.setattr(gstreamer, "Gst", Mock(CLOCK_TIME_NONE=-1))

    def publish(kind: object, callback: Callable[[object, object], object]) -> int:
        for i in range(61):
            buffer = SimpleNamespace(pts=0 if bad_pts else i * 33_333_333)
            callback(pad, Mock(get_buffer=Mock(return_value=buffer)))
        return 17

    pad.add_probe.side_effect = publish
    reader = Mock(return_value=(5000000, 2.0))
    if bad_pts:
        with pytest.raises(AssertionError):
            observe(source, "fixed", reader)
    else:
        assert observe(source, "fixed", reader) == [(5000000, 2.0)] * 30
        assert reader.call_args_list[0].args[0].pts == 30 * 33_333_333
    assert reader.call_count == 30
    pad.remove_probe.assert_called_once_with(17)
