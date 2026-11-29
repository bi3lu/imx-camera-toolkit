"""Exercise the public inference demo with synthetic capture and a real client."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from imx_camera_toolkit.camera import CameraStats, GpuCamera, GpuFrame
from imx_camera_toolkit.inference import FrameSpec, InferenceResult, TensorOutput
from imx_camera_toolkit.production_preview import ProductionPreviewServer
from imx_camera_toolkit.testing import mock_gpu_frame

_ROOT = Path(__file__).resolve().parents[2]


def _launch(model: Path, port: str, lifecycle: Path) -> None:
    """Run the example with one synthetic NVMM frame and no hardware imports."""
    from examples import mcp_inference_app
    from imx_camera_toolkit._internal.mcp import inference_adapter

    clock = monotonic_ns()

    def record(event: str) -> None:
        """Record ownership order and simulate diagnostics from native code."""
        with lifecycle.open("a", encoding="utf-8") as log:
            log.write(f"{event}\n")
        os.write(1, f"{event}\n".encode())

    class Camera(GpuCamera):
        """Publish one frame on the first status read to control result timing."""

        def start(self) -> None:
            """Open the one synthetic capture."""
            assert not self.running
            self._running.set()
            self._recovery.set_state("running")
            record("camera start")

        def stats(self) -> CameraStats:
            """Publish once when the client first asks for camera status."""
            assert self.running
            if not self.frame_available:
                frame = mock_gpu_frame(
                    object(),
                    width=self._config.output_width,
                    height=self._config.output_height,
                    timestamp_ns=clock - 5_000_000,
                )
                self._gpu_publisher.publish(frame)
                self._frame_hub.publish(frame)
            return replace(super().stats(), has_published_frame=True)

        def stop(self) -> None:
            """Release the synthetic capture exactly once."""
            assert self.running
            super().stop()
            record("camera stop")

    class Runner:
        """Use the prepared layout and expose one output descriptor."""

        def __init__(self, *_: object, **__: object) -> None:
            """Accept the demo's runner configuration without loading CUDA."""
            self.prepared_frame_spec: FrameSpec | None = None

        def prepare(self, frame_spec: FrameSpec) -> None:
            """Track one preparation before capture and inference."""
            assert self.prepared_frame_spec is None
            self.prepared_frame_spec = frame_spec
            record("runner prepare")

        def infer(self, frame: GpuFrame) -> InferenceResult:
            """Project one synthetic result from the prepared layout."""
            assert self.prepared_frame_spec == FrameSpec.from_gpu_frame(frame)
            return InferenceResult(
                frame.sequence,
                frame.timestamp_ns,
                500_000,
                (TensorOutput("scores", (1, 3), "float32", object()),),
            )

        def close(self) -> None:
            """Record when the worker releases its runner."""
            record("runner close")

    class Preview(ProductionPreviewServer):
        """Track the live preview transport through shutdown."""

        def stop(self) -> None:
            """Close preview before its source stops."""
            super().stop()
            record("preview stop")

    argv = [
        "mcp_inference_app.py",
        str(model),
        "--model-id",
        "demo-model",
        "--allow-unsigned-model",
        "--port",
        port,
        "--enable-snapshot",
    ]
    with (
        patch.object(mcp_inference_app, "GpuCamera", Camera),
        patch.object(mcp_inference_app, "TensorRTRunner", Runner),
        patch.object(mcp_inference_app, "ProductionPreviewServer", Preview),
        patch.object(sys, "argv", argv),
        patch.object(
            inference_adapter, "time", SimpleNamespace(monotonic_ns=lambda: clock)
        ),
    ):
        mcp_inference_app.main()


@pytest.mark.integration
@pytest.mark.skipif(os.name != "posix", reason="POSIX pipes")
def test_public_demo_shares_lifecycle_with_preview(
    tmp_path: Path, free_tcp_port: int
) -> None:
    """Check live HTTP, absent and stale results, timing rejection, and EOF."""
    pytest.importorskip("uvicorn")
    pytest.importorskip("mcp")
    from mcp import Client, StdioServerParameters
    from mcp_types import CallToolResult, TextContent

    model = tmp_path / "demo.onnx"
    model.touch()
    lifecycle = tmp_path / "lifecycle.log"
    server = StdioServerParameters(
        command=sys.executable,
        args=[
            "-c",
            "import runpy, sys; from pathlib import Path; "
            "runpy.run_path(sys.argv[1])['_launch']("
            "Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))",
            str(Path(__file__).resolve()),
            str(model),
            str(free_tcp_port),
            str(lifecycle),
        ],
        cwd=_ROOT,
    )

    def failure(result: CallToolResult, code: str) -> dict[str, object]:
        """Read the typed MCP error from its single text block."""
        assert result.is_error is True and len(result.content) == 1
        block = result.content[0]
        assert isinstance(block, TextContent)
        detail: dict[str, object] = json.loads(block.text)
        assert detail["code"] == code
        return detail

    async def scenario() -> None:
        async with Client(server) as client:
            assert {tool.name for tool in (await client.list_tools()).tools} == {
                "camera_status",
                "camera_capabilities",
                "camera_snapshot",
                "inference_status",
                "inference_latest",
            }
            async with httpx.AsyncClient(trust_env=False) as http:
                health = await http.get(f"http://127.0.0.1:{free_tcp_port}/healthz")
                assert health.status_code == 200 and health.json() == {"status": "ok"}

            failure(await client.call_tool("inference_latest"), "no_inference_result")
            camera = (await client.call_tool("camera_status")).structured_content
            assert camera is not None and camera["state"] == "ready"
            assert camera["backend"] == "gpu"
            while True:
                status = (await client.call_tool("inference_status")).structured_content
                assert status is not None
                if status["state"] == "running":
                    break
                assert status["state"] == "initializing"
                await asyncio.sleep(0.05)

            failure(
                await client.call_tool("inference_latest", {"max_age_ms": 4}),
                "stale_inference_result",
            )
            result = (await client.call_tool("inference_latest")).structured_content
            assert result is not None
            assert result["sequence_domain"] == "raw_capture"
            assert result["snapshot_correlation"] == "unknown"
            assert result["payload"] == {
                "output_count": 1,
                "outputs": [{"name": "scores", "shape": [1, 3], "dtype": "float32"}],
            }
            snapshot = failure(
                await client.call_tool("camera_snapshot"), "snapshot_unavailable"
            )
            assert snapshot["details"] == {"reason": "timing_unavailable"}

        assert lifecycle.read_text().splitlines() == [
            "runner prepare",
            "camera start",
            "preview stop",
            "runner close",
            "camera stop",
        ]

    asyncio.run(asyncio.wait_for(scenario(), 10))
