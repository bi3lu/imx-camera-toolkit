"""Exercise the installed local MCP command against a physical CSI sensor."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import time
from importlib import import_module
from pathlib import Path

import pytest

pytestmark = pytest.mark.hardware


@pytest.mark.parametrize("enable_snapshot", [False, True], ids=["observer", "snapshot"])
def test_packaged_mcp_cpu_camera(enable_snapshot: bool) -> None:
    """Launch the installed CLI over private pipes and close it after capture."""
    sensor = os.environ.get("IMX_CAMERA_SENSOR")
    if sensor not in {"IMX219", "IMX477"}:
        pytest.skip("set IMX_CAMERA_SENSOR to the physical IMX219 or IMX477 sensor")

    pytest.importorskip("mcp")
    from mcp import Client, StdioServerParameters
    from mcp_types import ImageContent, TextContent

    sensor_id = os.environ.get("IMX_CAMERA_SENSOR_ID", "0")
    executable = Path(sys.executable).with_name("imx-camera")
    assert (
        executable.is_file()
    ), f"install the toolkit in {sys.executable}'s environment"
    arguments = ["mcp", "--sensor-id", sensor_id]
    expected_tools = {"camera_status", "camera_capabilities"}
    if enable_snapshot:
        arguments.append("--enable-snapshot")
        expected_tools.add("camera_snapshot")

    async def smoke() -> None:
        server = StdioServerParameters(command=str(executable), args=arguments)
        async with Client(server) as client:
            assert client.protocol_version == "2026-07-28"
            listed = await client.list_tools()
            assert {tool.name for tool in listed.tools} == expected_tools

            while True:
                status = await client.call_tool("camera_status")
                assert not status.is_error
                assert status.structured_content is not None
                assert status.structured_content["backend"] == "cpu"
                state = status.structured_content["state"]
                if state == "ready":
                    break
                assert state in {"starting", "recovering"}
                await asyncio.sleep(0.1)

            metadata = None
            if enable_snapshot:
                import cv2

                np = import_module("numpy")
                result = await client.call_tool(
                    "camera_snapshot", {"max_age_ms": 2000, "wait_ms": 500}
                )
                assert not result.is_error
                metadata = result.structured_content
                assert metadata is not None
                text, image = result.content
                assert isinstance(text, TextContent)
                assert json.loads(text.text) == metadata
                assert isinstance(image, ImageContent)
                assert image.mime_type == metadata["mime_type"] == "image/jpeg"
                data = base64.b64decode(image.data, validate=True)
                assert len(data) == metadata["jpeg_bytes"] <= 524_288
                decoded = cv2.imdecode(
                    np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                assert decoded is not None
                assert decoded.shape == (metadata["height"], metadata["width"], 3)
                assert metadata["sequence_domain"] == "jpeg_publication"
                assert metadata["age_clock"] == "server_monotonic"
                assert 0 <= metadata["age_ms"] <= 2000

                fixed_source = await client.call_tool(
                    "camera_snapshot", {"max_width": 1}
                )
                assert fixed_source.is_error
                (error_block,) = fixed_source.content
                assert isinstance(error_block, TextContent)
                error = json.loads(error_block.text)
                assert error["code"] == "snapshot_unavailable"
                assert error["details"]["reason"] == "constraints_unsupported"

            capabilities = await client.call_tool("camera_capabilities")
            assert not capabilities.is_error
            assert capabilities.structured_content is not None
            assert capabilities.structured_content["frame_format"] == "BGR_CPU"
            snapshot = capabilities.structured_content["snapshot"]
            assert snapshot["configured"] is enable_snapshot
            if enable_snapshot:
                assert snapshot["source_supported"] is True

            print(
                json.dumps(
                    {
                        "protocol": client.protocol_version,
                        "sensor": sensor,
                        "sensor_id": int(sensor_id),
                        "tools": sorted(expected_tools),
                        "status": status.structured_content,
                        "capabilities": capabilities.structured_content,
                        "snapshot": metadata,
                    },
                    sort_keys=True,
                )
            )

    asyncio.run(asyncio.wait_for(smoke(), timeout=30))


def test_live_controls_preserve_shared_capture() -> None:
    """Verify one live transition with shared raw and JPEG consumers."""
    _exercise_controls(direct=False)


def test_direct_argus_ranges() -> None:
    """Isolate dynamic GObject range writes from the toolkit V4L2 path."""
    if os.getenv("IMX_MCP_DIRECT_ARGUS") != "1":
        pytest.skip("explicitly enable the separate direct Argus diagnostic")
    _exercise_controls(direct=True)


def _exercise_controls(*, direct: bool) -> None:
    """Compare an approved fixed pair with automatic capture on a fresh pipeline."""
    from imx_camera_toolkit import Camera, CameraConfig
    from imx_camera_toolkit._internal.camera.controls.argus import parse_argus_property
    from imx_camera_toolkit._internal.mcp.control_adapter import (
        ControlPolicy,
        LiveControls,
    )
    from imx_camera_toolkit._internal.mcp.errors import MCPError
    from imx_camera_toolkit.camera_control import CameraController, CameraSettings
    from tests.hardware.argus_controls import observe, source_for, verify_effective

    if os.environ.get("IMX_CAMERA_SENSOR") not in {"IMX219", "IMX477"}:
        pytest.skip("set IMX_CAMERA_SENSOR for physical control validation")
    exposure = os.environ.get("IMX_MCP_TEST_EXPOSURE_US")
    gain = os.environ.get("IMX_MCP_TEST_GAIN")
    if exposure is None or gain is None:
        pytest.skip("select both fixed controls approved for the active sensor mode")
    exposure_us, linear_gain = int(exposure), float(gain)
    sensor = int(os.environ["IMX_CAMERA_SENSOR_ID"])
    mode = int(os.environ["IMX_MCP_APPROVED_MODE"])
    adapter = os.getenv("IMX_MCP_SENSOR_METADATA")
    reader = import_module(adapter).read if adapter else None
    if mode < 0:
        raise ValueError("An explicit approved sensor mode is required")
    if reader is not None:
        ns = int(os.environ["IMX_MCP_EXPOSURE_TOLERANCE_NS"])
        linear = float(os.environ["IMX_MCP_GAIN_TOLERANCE"])
        if not (0 <= ns < exposure_us * 1000 and 0 <= linear < linear_gain):
            raise ValueError("Invalid sensor quantization bounds")
    config = CameraConfig(
        sensor_id=sensor,
        sensor_mode=mode,
        capture_width=1280,
        capture_height=720,
        output_width=1280,
        output_height=720,
        fps=30,
        enable_preview=True,
    )
    camera = Camera(config)
    controller = CameraController(
        initial_settings=CameraSettings(sensor_mode=mode),
        runtime_handler=lambda update: camera.apply_argus_properties(
            update.source_properties,
            restart_required=update.restart_required,
            allow_restart=False,
        ),
    )
    controls = LiveControls(
        ControlPolicy(
            controller, 1000, (exposure_us, exposure_us), (linear_gain, linear_gain)
        )
    )
    with camera:
        subscription = camera.subscribe_latest("live-control-validation")
        try:
            before = subscription.receive(timeout=3)
            number, jpeg = camera.wait_for_jpeg(0, timeout=3)
            assert before is not None and jpeg
            source = source_for(camera, sensor, mode)
            assert not source.get_property("aelock")
            baseline = camera.stats()
            initial = observe(source, "automatic", reader)
            patch = {"controls": {"exposure_us": exposure_us, "gain": linear_gain}}
            print(
                "direct" if direct else "toolkit",
                "apply",
                time.monotonic_ns(),
                flush=True,
            )
            if direct:
                proposed = CameraController().update(
                    exposure_us=exposure_us, gain=linear_gain
                )
                for assignment in proposed.source_properties:
                    key, value = parse_argus_property(assignment)
                    if key in {"exposuretimerange", "gainrange"}:
                        print("set", key, time.monotonic_ns(), flush=True)
                        source.set_property(key, value)
                        assert source.get_property(key) == value
            else:
                update = controls.apply(patch, lambda: True)
                assert update.revision == 1 and not update.restart_required
                assert controls.apply(patch, lambda: True).changed_fields == ()
                for field in ("gain", "exposure_us"):
                    with pytest.raises(MCPError) as denied:
                        controls.apply({"controls": {field: None}}, lambda: True)
                    assert denied.value.code == "permission_denied"
                assert (
                    controller.revision == 1 and controller.settings == update.settings
                )
            fixed = observe(source, "fixed", reader)
            assert not source.get_property("aelock")
            # Discard publications already pending when the transition finished.
            pending = subscription.receive(timeout=3)
            after = subscription.receive(timeout=3)
            assert pending is not None and after is not None
            assert after.sequence > pending.sequence > before.sequence
            next_number, _ = camera.wait_for_jpeg(number, timeout=3)
            last_number, jpeg = camera.wait_for_jpeg(next_number, timeout=3)
            assert last_number > next_number > number and jpeg
            assert camera.stats().recovery_count == baseline.recovery_count == 0
            assert source_for(camera, sensor, mode) is source
        finally:
            subscription.close()

    with Camera(config) as fresh:
        _, fresh_jpeg = fresh.wait_for_jpeg(0, timeout=3)
        assert fresh_jpeg
        restored = source_for(fresh, sensor, mode)
        assert not restored.get_property("aelock")
        assert restored.get_property("exposuretimerange") is None
        assert restored.get_property("gainrange") is None
        reopened = observe(restored, "reopened", reader)
        if reader is not None:
            print("Change scene illumination now and hold it steady", flush=True)
            time.sleep(3)
            relit = observe(restored, "relit", reader)
        assert fresh.stats().recovery_count == 0

    if reader is None or min(map(len, (initial, fixed, reopened, relit))) < 30:
        pytest.skip("BLOCKED: incomplete per-frame exposure and analog gain metadata")
    verify_effective(
        initial, fixed, reopened, relit, (exposure_us * 1000, linear_gain), (ns, linear)
    )
