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
from unittest.mock import MagicMock, patch

import httpx
import pytest

from imx_camera_toolkit.camera import (
    CameraStats,
    FrameFormat,
    GpuCamera,
    GpuFrame,
    MemoryType,
)
from imx_camera_toolkit.inference import (
    EngineBuildError,
    FrameSpec,
    InferenceResult,
    ShapeProfile,
    TensorOutput,
    TensorRTRunner,
)
from imx_camera_toolkit.production_preview import ProductionPreviewServer
from imx_camera_toolkit.testing import mock_gpu_frame

_ROOT = Path(__file__).resolve().parents[2]


def _launch(
    model: Path, port: str, lifecycle: Path, *, automatic: bool = False
) -> None:
    """Run the example with one synthetic NVMM frame and no hardware imports."""
    from examples import mcp_inference_app
    from imx_camera_toolkit._internal.mcp import inference_adapter

    setup = "--prepare-only" in sys.argv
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
            if automatic:
                self.stats()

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

    class Runner(TensorRTRunner):
        """Use the prepared layout and expose one output descriptor."""

        def __init__(self, *_: object, **options: object) -> None:
            """Accept the demo's runner configuration without loading CUDA."""
            assert options["require_cached_engine"] is (not setup)
            self.spec: FrameSpec | None = None
            self._cache_hit = not setup

        def prepare(self, frame_spec: FrameSpec) -> None:
            """Track one preparation before capture and inference."""
            assert self.spec is None
            self.spec = frame_spec
            record("runner prepare")

        def infer(self, frame: GpuFrame) -> InferenceResult:
            """Project one synthetic result from the prepared layout."""
            assert self.spec == FrameSpec.from_gpu_frame(frame)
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
    if setup:
        argv.append("--prepare-only")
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

    async def first_launch() -> None:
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

    async def relaunch() -> None:
        async with Client(server) as relaunched:
            assert len((await relaunched.list_tools()).tools) == 5

    async def scenario() -> None:
        await asyncio.wait_for(first_launch(), 15)
        await asyncio.wait_for(relaunch(), 15)

    asyncio.run(scenario())
    assert lifecycle.read_text().splitlines() == 2 * [
        "runner prepare",
        "camera start",
        "preview stop",
        "runner close",
        "camera stop",
    ]


@pytest.mark.integration
def test_cached_launch_rejects_unusable_engines_and_rechecks_trust(
    tmp_path: Path,
) -> None:
    """Use real cache metadata with synthetic CUDA and TensorRT bindings."""
    model = tmp_path / "demo.onnx"
    model.write_bytes(b"model")
    shape = (1, 3, 32, 32)
    spec = FrameSpec(640, 480, FrameFormat.NV12_NVMM, MemoryType.NVMM)
    runtime = MagicMock()
    runtime.__version__ = "10.3"
    interop = MagicMock()
    interop.compute_capability.return_value = (8, 7)
    engine = MagicMock()
    engine.num_io_tensors = 2
    engine.get_tensor_name.side_effect = ("input", "output") * 3
    engine.get_tensor_mode.side_effect = (
        runtime.TensorIOMode.INPUT,
        runtime.TensorIOMode.OUTPUT,
    ) * 3
    context = engine.create_execution_context.return_value
    context.infer_shapes.return_value = []
    context.get_tensor_shape.return_value = shape
    deserialize = runtime.Runtime.return_value.deserialize_cuda_engine
    deserialize.return_value = engine

    def runner(*, cached: bool, signed: bool = False) -> TensorRTRunner:
        """Share only the on-disk cache between independent launches."""
        return TensorRTRunner(
            model,
            cache_dir=tmp_path / "cache",
            input_name="input",
            shape_profile=ShapeProfile(shape, shape, shape),
            interop=interop,
            tensorrt_module=runtime,
            numpy_module=MagicMock(),
            require_cached_engine=cached,
            require_signed_model=signed,
            public_key_path=tmp_path / "key" if signed else None,
        )

    with patch.object(TensorRTRunner, "_build_engine", return_value=b"engine") as build:
        with (
            runner(cached=True) as direct,
            pytest.raises(EngineBuildError, match="Prepare"),
        ):
            direct.prepare(spec)
        build.assert_not_called()
        with runner(cached=False) as setup:
            setup.prepare(spec)
            assert not setup.cache_hit
        with runner(cached=True) as warm:
            warm.prepare(spec)
            assert warm.cache_hit
        with patch(
            "imx_camera_toolkit._internal.inference.tensorrt.verify_signed_model",
            side_effect=ValueError("invalid signature"),
        ) as verify:
            with (
                runner(cached=True, signed=True) as rejected,
                pytest.raises(ValueError, match="invalid signature"),
            ):
                rejected.prepare(spec)
            verify.assert_called_once()
        assert deserialize.call_count == 2
        deserialize.return_value = None
        with (
            runner(cached=True) as stale,
            pytest.raises(EngineBuildError, match="Prepare"),
        ):
            stale.prepare(spec)
        setup.engine_cache_path.write_bytes(b"corrupt")
        with (
            runner(cached=True) as corrupt,
            pytest.raises(EngineBuildError, match="Prepare"),
        ):
            corrupt.prepare(spec)
        assert deserialize.call_count == 3
        build.assert_called_once()
        deserialize.return_value = engine
        with runner(cached=False) as repair:
            repair.prepare(spec)
            assert not repair.cache_hit
        assert build.call_count == 2


@pytest.mark.integration
@pytest.mark.skipif(os.name != "posix", reason="POSIX pipes")
def test_two_phase_launch_records_first_result(
    tmp_path: Path, free_tcp_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the hardware launcher and both demo modes with a synthetic worker."""
    pytest.importorskip("uvicorn")
    pytest.importorskip("mcp")
    from tests.hardware import test_mcp_inference_jetson as benchmark

    script = tmp_path / "demo.py"
    model = tmp_path / "model.onnx"
    model.touch()
    lifecycle = tmp_path / "lifecycle"
    script.write_text(
        "from pathlib import Path\nimport sys, runpy\n"
        f"assert sys.argv.count({str(model)!r}) == 1\n"
        f"runpy.run_path({str(Path(__file__).resolve())!r})['_launch']("
        f"Path(sys.argv[1]), sys.argv[2], Path({str(lifecycle)!r}), automatic=True)\n"
    )
    monkeypatch.setattr(benchmark, "_DEMO", script)
    args = [str(model), str(free_tcp_port)]
    started = benchmark.prepare_demo(tmp_path, args, timeout=10)
    assert lifecycle.read_text().splitlines() == ["runner prepare", "runner close"]

    async def scenario() -> None:
        """Confirm that the initialized client remains usable until EOF."""
        async with benchmark.demo_client(tmp_path, args, started) as client:
            assert len((await client.list_tools()).tools) == 5

    asyncio.run(asyncio.wait_for(scenario(), 12))
    assert (tmp_path / "closed").exists()
    startup = json.loads((tmp_path / "startup.json").read_text())
    setup = json.loads((tmp_path / "prepare.json").read_text())
    init = json.loads((tmp_path / "initialize.json").read_text())
    assert init["initialized"] and setup["exit_code"] == 0
    assert (
        startup["total_to_first_result_ns"] >= setup["setup_ns"] + init["initialize_ns"]
    )
    assert startup["first_result_after_initialize_ns"] > 0
