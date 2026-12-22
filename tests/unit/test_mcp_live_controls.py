"""Verify atomic admission of remote camera control transitions."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from imx_camera_toolkit import Camera, GpuCamera
from imx_camera_toolkit._internal.camera.errors import CameraConfigurationError
from imx_camera_toolkit._internal.mcp.control_adapter import ControlPolicy, LiveControls
from imx_camera_toolkit._internal.mcp.errors import MCPError
from imx_camera_toolkit.camera_control import CameraController, CameraControlUpdate


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"camera_id": "other", "controls": {"gain": 2}},
        {"controls": {}},
        {"controls": {"gain": False}},
        {"controls": {"gain": "2"}},
        {"controls": {"gain": float("nan")}},
        {"controls": {"gain": 0}},
        {"controls": {"gain": 2, "exposure_us": 5000}},
        {"controls": {"sensor_mode": 1}},
        {"controls": {"gain": 2}, "allow_restart": True},
    ],
)
def test_control_rejects_entire_invalid_patch(arguments: object) -> None:
    """Reject unknown fields and invalid values before invoking the controller."""
    calls: list[CameraControlUpdate] = []
    controller = CameraController(runtime_handler=calls.append)
    controls = LiveControls(ControlPolicy(controller, 1000, gain=(1, 8)))
    with pytest.raises(MCPError) as error:
        controls.apply(arguments, lambda: True)
    assert error.value.code == "invalid_argument"
    assert controller.revision == 0 and not calls


def test_live_control_serializes_admission_and_preserves_noops() -> None:
    """Two competing changes share one interval and only one hardware apply."""
    entered, release = Event(), Event()

    def apply(update: CameraControlUpdate) -> None:
        entered.set()
        assert release.wait(2)

    controller = CameraController(runtime_handler=apply)
    controls = LiveControls(
        ControlPolicy(controller, 60000, gain=(1, 8), exposure_us=(1, 10000))
    )

    def write(value: float | None) -> CameraControlUpdate:
        return controls.apply({"controls": {"gain": value}}, lambda: True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(write, 2)
        try:
            assert entered.wait(2)
            second = pool.submit(write, 3)
        finally:
            release.set()
        assert first.result(2).revision == 1
        with pytest.raises(MCPError) as limited:
            second.result(2)
    assert limited.value.code == "rate_limited"
    assert write(2).changed_fields == ()
    with pytest.raises(MCPError) as denied:
        write(None)
    assert denied.value.code == "permission_denied"
    assert controller.settings.gain == 2 and controller.revision == 1


def test_failed_live_apply_preserves_committed_state() -> None:
    """Preserve both fields and revision after a failed combined update."""

    def fail(update: CameraControlUpdate) -> None:
        raise RuntimeError("device unavailable")

    controller = CameraController(runtime_handler=fail)
    initial = controller.settings
    controls = LiveControls(
        ControlPolicy(controller, 1, gain=(1, 8), exposure_us=(1, 10000))
    )
    with pytest.raises(RuntimeError, match="device unavailable"):
        controls.apply({"controls": {"exposure_us": 5000, "gain": 2}}, lambda: True)
    assert controller.settings == initial and controller.revision == 0


@pytest.mark.parametrize("camera_type", [Camera, GpuCamera])
def test_live_only_camera_handler_rejects_rebuild(
    camera_type: type[Camera] | type[GpuCamera],
) -> None:
    """A missing live source cannot silently reconfigure the camera."""
    camera = camera_type()
    with pytest.raises(CameraConfigurationError, match="live Argus control"):
        camera.apply_argus_properties(("wbmode=auto",), allow_restart=False)


def test_policy_bounds_and_elapsed_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject out-of-policy values and admit a write at the exact next interval."""
    from types import SimpleNamespace

    from imx_camera_toolkit._internal.mcp import control_adapter

    controller = CameraController(runtime_handler=lambda update: None)
    with pytest.raises(ValueError):
        ControlPolicy(controller, 1)
    with pytest.raises(ValueError):
        ControlPolicy(controller, 0, gain=(1, 2))
    with pytest.raises(ValueError):
        ControlPolicy(controller, 1, exposure_us=(5000, 4999))
    controls = LiveControls(ControlPolicy(controller, 1000, exposure_us=(4000, 6000)))
    now = 0
    monkeypatch.setattr(
        control_adapter, "time", SimpleNamespace(monotonic_ns=lambda: now)
    )
    for value in (True, 4999.0, 3999, 6001):
        with pytest.raises(MCPError) as invalid:
            controls.apply({"controls": {"exposure_us": value}}, lambda: True)
        assert invalid.value.code == "invalid_argument"
    patch = {"controls": {"exposure_us": 4000}}
    with pytest.raises(MCPError) as denied:
        controls.apply(patch, lambda: False)
    assert denied.value.code == "permission_denied" and controller.revision == 0
    assert controls.apply(patch, lambda: True).revision == 1
    now = 1_000_000_000
    assert (
        controls.apply({"controls": {"exposure_us": 6000}}, lambda: True).revision == 2
    )


@pytest.fixture
def imx219_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Bind the video node to a linear fixed-point IMX219 mode."""
    from imx_camera_toolkit._internal.camera.controls import v4l2

    monkeypatch.setattr(v4l2, "_SYS", tmp_path)
    video = tmp_path / "class/video4linux/video0"
    video.mkdir(parents=True)
    (video / "name").write_text("vi-output, imx219 10-0010\n")
    mode = tmp_path / "bus/i2c/devices/10-0010/of_node/mode4"
    mode.mkdir(parents=True)
    for field, value in {
        "gain_factor": 16,
        "min_gain_val": 16,
        "max_gain_val": 170,
        "step_gain_val": 1,
    }.items():
        (mode / field).write_bytes(f"{value}\0".encode())
    return mode


def test_live_imx219_units_and_revision(
    imx219_mode: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the CPU live path through the device command and failed retry."""
    from unittest.mock import Mock

    from imx_camera_toolkit._internal.camera.controls import v4l2
    from imx_camera_toolkit._internal.camera.errors import CameraReadError
    from imx_camera_toolkit._internal.mcp import control_adapter

    now = 0
    monkeypatch.setattr(control_adapter, "time", Mock(monotonic_ns=lambda: now))
    run = Mock(return_value=Mock(returncode=0))
    monkeypatch.setattr(v4l2, "subprocess", Mock(run=run))
    camera = Camera()
    backend = Mock()
    monkeypatch.setattr(camera, "_backend", backend)
    monkeypatch.setattr(camera, "_running", Mock(is_set=lambda: True))
    controller = CameraController(
        runtime_handler=lambda update: camera.apply_argus_properties(
            update.source_properties, allow_restart=False
        )
    )
    controls = LiveControls(ControlPolicy(controller, 1, (1000, 5000), (1, 3)))
    patch = {"controls": {"exposure_us": 5000, "gain": 2.0}}
    update = controls.apply(patch, lambda: True)
    assert update.revision == 1
    assert controls.apply(patch, lambda: True).changed_fields == ()
    for field in ("gain", "exposure_us"):
        with pytest.raises(MCPError) as denied:
            controls.apply({"controls": {field: None}}, lambda: True)
        assert denied.value.code == "permission_denied"
    run.assert_called_once_with(
        ["v4l2-ctl", "-d", "/dev/video0", "--set-ctrl=exposure=5000,gain=32"],
        check=False,
        capture_output=True,
        text=True,
        timeout=2.0,
    )
    for call in backend.argus_source.set_property.call_args_list:
        assert call.args[0] not in {
            "exposuretimerange",
            "gainrange",
            "ispdigitalgainrange",
            "aelock",
        }
    now = 1_000_000
    run.return_value.returncode = 1
    with pytest.raises(CameraReadError):
        controls.apply({"controls": {"gain": 3, "exposure_us": 4000}}, lambda: True)
    assert run.call_count == 2
    assert controller.revision == 1 and controller.settings == update.settings
    assert camera._argus_properties == update.source_properties


@pytest.mark.parametrize("invalid", ["missing", "ambiguous", "decibel", "outside"])
def test_imx219_rejects_unsupported_gain_before_writing(
    imx219_mode: Path, invalid: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unsupported gain must also prevent the paired exposure write."""
    from shutil import copytree
    from unittest.mock import Mock

    from imx_camera_toolkit._internal.camera.controls.v4l2 import V4L2Controls
    from imx_camera_toolkit._internal.camera.errors import CameraReadError

    if invalid == "missing":
        (imx219_mode / "gain_factor").unlink()
    elif invalid == "ambiguous":
        other = copytree(imx219_mode, imx219_mode.with_name("mode2"))
        (other / "gain_factor").write_bytes(b"32\0")
    elif invalid == "decibel":
        (imx219_mode.parent / "use_decibel_gain").write_bytes(b"true\0")
    else:
        (imx219_mode / "max_gain_val").write_bytes(b"31\0")
    device = V4L2Controls(0)
    write = Mock()
    monkeypatch.setattr(device, "set_controls", write)
    with pytest.raises(CameraReadError):
        device.apply_manual_controls(
            (), ('exposuretimerange="5000000 5000000"', 'gainrange="2 2"')
        )
    write.assert_not_called()
