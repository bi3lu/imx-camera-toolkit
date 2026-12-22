"""Own and instrument one capture process for matched Jetson trials."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
import sys
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, get_ident
from time import monotonic_ns, process_time
from typing import Any

from anyio import create_task_group, fail_after

from imx_camera_toolkit._internal.inference.interop import InteropRuntime
from imx_camera_toolkit._internal.telemetry import TegrastatsSampler
from imx_camera_toolkit.camera import (
    Camera,
    CameraConfig,
    FrameFormat,
    GpuCamera,
    GpuFrame,
    MemoryType,
    VideoEncoderBackend,
    VideoEncoderConfig,
)
from imx_camera_toolkit.consumers import InferenceConsumer
from imx_camera_toolkit.inference import (
    FrameSpec,
    InferenceResult,
    ShapeProfile,
    TensorRTRunner,
)
from imx_camera_toolkit.mcp import InferencePayloadSerializer, serve_local_stdio
from imx_camera_toolkit.production_preview import (
    PreviewTransport,
    ProductionPreviewConfig,
    ProductionPreviewServer,
    create_production_preview_app,
)


@dataclass(frozen=True)
class Trial:
    """Requested capture and workload profile for one isolated process."""

    backend: str
    jpeg: bool = False
    inference: bool = False
    preview: bool = False
    mcp: bool = False
    height: int = 720
    recover_capture: bool = False

    def camera_config(self, sensor_id: int) -> CameraConfig:
        """Keep capture and publication settings identical across a pair."""
        return CameraConfig(
            sensor_id=sensor_id,
            output_width=1280 if self.height == 720 else 1920,
            output_height=self.height,
            enable_preview=self.jpeg,
        )


def model_digest(model: Path) -> str:
    """Hash a model or engine without retaining the file contents."""
    digest = hashlib.sha256()
    with model.open("rb") as contents:
        for chunk in iter(lambda: contents.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_shape() -> tuple[int, int, int, int]:
    """Resolve the same fixed NCHW profile used by the demo."""
    height = int(os.getenv("IMX_MCP_INPUT_HEIGHT", "640"))
    width = int(os.getenv("IMX_MCP_INPUT_WIDTH", "640"))
    return (1, 3, height, width)


def make_runner(
    model: Path,
    cache: Path,
    *,
    interop: InteropRuntime | None = None,
    precision: str | None = None,
    require_cached_engine: bool = False,
    runner_type: type[TensorRTRunner] = TensorRTRunner,
) -> TensorRTRunner:
    """Prepare a comparable operator-supplied model and trust configuration."""
    key = os.getenv("IMX_MCP_MODEL_PUBLIC_KEY")
    if bool(key) == (os.getenv("IMX_MCP_ALLOW_UNSIGNED_MODEL") == "1"):
        raise ValueError("select one model trust mode for the benchmark")
    shape = model_shape()
    return runner_type(
        model,
        cache_dir=cache,
        input_name=os.getenv("IMX_MCP_INPUT_NAME") or None,
        shape_profile=ShapeProfile(shape, shape, shape),
        precision=(
            os.getenv("IMX_MCP_PRECISION", "fp16") if precision is None else precision
        ),
        interop=interop,
        require_cached_engine=require_cached_engine,
        require_signed_model=bool(key),
        public_key_path=Path(key) if key else None,
    )


class Latencies:
    """Keep exact means and bounded one-millisecond histograms for soak runs."""

    def __init__(self) -> None:
        """Initialize one timing accumulator."""
        self.total_ns = 0
        self.count = 0
        self.bins: Counter[int] = Counter()

    def add(self, elapsed_ns: int) -> None:
        """Record a sample, placing values above five seconds in overflow."""
        self.total_ns += elapsed_ns
        self.count += 1
        self.bins[min((elapsed_ns + 999_999) // 1_000_000, 5001)] += 1

    def report(self) -> dict[str, object]:
        """Return timings and bins, including a separately identifiable overflow."""
        return {
            "count": self.count,
            "mean_ms": self.total_ns / self.count / 1e6 if self.count else None,
            "upper_bound_ms": dict(sorted(self.bins.items())),
        }


class MeasuredRunner:
    """Observe the demo runner without reading tensors or holding frame leases."""

    def __init__(self, runner: TensorRTRunner) -> None:
        """Retain the wrapped runner and fixed-size telemetry."""
        self.runner = runner
        self.consumer: InferenceConsumer | None = None
        self.window = (0, 0)
        self.lock = Lock()
        self.calls = 0
        self.completed = 0
        self.off_worker_calls = 0
        self.duplicate_sequences = 0
        self.last_sequence = -1
        self.inference = Latencies()
        self.frame_to_result = Latencies()

    def prepare(self, spec: FrameSpec) -> None:
        """Prepare the wrapped TensorRT runner."""
        self.runner.prepare(spec)

    def close(self) -> None:
        """Release TensorRT resources through the worker's owner."""
        self.runner.close()

    def infer(self, frame: GpuFrame) -> InferenceResult:
        """Count all calls and record each completion inside the window."""
        with self.lock:
            self.calls += 1
            if self.consumer is None or self.consumer.thread_ident != get_ident():
                self.off_worker_calls += 1
            if frame.sequence <= self.last_sequence:
                self.duplicate_sequences += 1
            self.last_sequence = frame.sequence

        result = self.runner.infer(frame)
        with self.lock:
            finished = monotonic_ns()
            self.completed += 1
            if self.window[0] <= finished < self.window[1]:
                self.inference.add(result.inference_time_ns)
                self.frame_to_result.add(finished - frame.timestamp_ns)

        return result

    def report(self) -> dict[str, object]:
        """Read the runner counters and measured completion timings together."""
        with self.lock:
            return {
                "calls": self.calls,
                "completed": self.completed,
                "off_worker_calls": self.off_worker_calls,
                "duplicate_sequences": self.duplicate_sequences,
                "cache_hit": self.runner.cache_hit,
                "inference": self.inference.report(),
                "frame_to_result": self.frame_to_result.report(),
            }


def resources() -> dict[str, object]:
    """Read current Linux RSS, file descriptors and device thermal zones."""
    status = Path("/proc/self/status").read_text()
    rss = next(
        int(line.split()[1])
        for line in status.splitlines()
        if line.startswith("VmRSS:")
    )
    thermal = {}
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            thermal[zone.name] = {
                "type": (zone / "type").read_text().strip(),
                "millidegrees_c": int((zone / "temp").read_text()),
            }
        except (OSError, ValueError):
            # Some inactive zones expose neither a valid reading nor a type.
            continue
    return {
        "rss_kib": rss,
        "threads": len(list(Path("/proc/self/task").iterdir())),
        "fd_count": len(list(Path("/proc/self/fd").iterdir())),
        "thermal": thermal,
    }


async def measure(
    directory: Path,
    camera: Camera | GpuCamera,
    inference: InferenceConsumer | None,
    runner: MeasuredRunner | None,
    preview: ProductionPreviewServer | None,
) -> None:
    """Sample one synchronized interval and write JSON even with native log output."""
    if isinstance(camera, RecoveringCamera):
        with fail_after(30):
            while not (directory / "inject").exists():
                await asyncio.sleep(0.02)
            initial = camera.stats().recovery_count
            camera.inject_failure.set()
            while camera.stats().recovery_count == initial:
                await asyncio.sleep(0.02)
            number, _ = await asyncio.to_thread(camera.wait_for_jpeg, 0, timeout=1)
            following, jpeg = await asyncio.to_thread(
                camera.wait_for_jpeg, number, timeout=3
            )
            assert jpeg and following > number
            (directory / "recovered").touch()

    while not (directory / "start.json").exists():
        await asyncio.sleep(0.02)
    start, stop = json.loads((directory / "start.json").read_text())
    if runner is not None:
        with runner.lock:
            runner.window = start, stop
    await asyncio.sleep(max(0.0, (start - monotonic_ns()) / 1e9))

    def counters() -> dict[str, object]:
        """Snapshot cumulative counters without touching pixel or tensor data."""
        data: dict[str, object] = {
            "at_ns": monotonic_ns(),
            "process_cpu_seconds": process_time(),
            "camera": asdict(camera.stats()),
            "jpeg_frames": camera.frames_encoded,
        }
        if inference is not None and runner is not None:
            data["worker"] = inference.health()
            data["runner"] = runner.report()
        if preview is not None:
            stats = preview.stats()
            stream = stats.stream
            data["preview"] = {
                "transport": stats.transport.value,
                "encoder_backend": stats.encoder_backend,
                "encode": asdict(stats.encode),
                "clients": [asdict(client) for client in stats.clients],
                "stream": {
                    "codec": stream.codec.value,
                    "width": stream.width,
                    "height": stream.height,
                    "fps": stream.fps,
                    "profile": stream.profile,
                    "level": stream.level,
                    "profile_level_id": stream.profile_level_id,
                },
            }
        return data

    sampler = TegrastatsSampler(interval_ms=1000)
    sampler.start()
    try:
        before = counters()
        samples = []
        with (directory / "resources.jsonl").open("x", buffering=1) as journal:
            while True:
                sample = {"at_ns": monotonic_ns(), **resources()}
                samples.append(sample)
                journal.write(json.dumps(sample, allow_nan=False) + "\n")
                remaining = (stop - monotonic_ns()) / 1e9
                if remaining <= 0:
                    break
                await asyncio.sleep(min(1.0, remaining))
        after = counters()
    finally:
        gpu = sampler.stop()

    temporary = directory / "window.tmp"
    temporary.write_text(
        json.dumps(
            {
                "start": before,
                "stop": after,
                "resources": samples,
                "device_gpu_percent": gpu,
                "gpu_samples": sampler.sample_count,
            },
            indent=2,
            allow_nan=False,
        )
    )
    temporary.replace(directory / "window.json")


class RecoveringCamera(Camera):
    """Inject one capture-loop failure and reopen the physical backend normally."""

    def __init__(self, config: CameraConfig) -> None:
        """Arm the fault only when the connected test client requests it."""
        super().__init__(config)
        self.inject_failure = Event()

    def _process_frame(self, frame: Any) -> Any:
        """Fail once before publishing the next physical BGR frame."""
        if self.inject_failure.is_set():
            self.inject_failure.clear()
            raise RuntimeError("controlled soak capture failure")
        return super()._process_frame(frame)


async def run(directory: Path, trial: Trial, model: Path, cache: Path) -> None:
    """Use one camera for the window and close consumers before capture."""
    from examples.mcp_inference_app import _http_preview, map_tensor_metadata

    config = trial.camera_config(int(os.getenv("IMX_CAMERA_SENSOR_ID", "0")))
    camera: Camera | GpuCamera
    if trial.backend == "cpu":
        camera = RecoveringCamera(config) if trial.recover_capture else Camera(config)
    else:
        video = (
            VideoEncoderConfig(
                backend=VideoEncoderBackend(
                    os.getenv("IMX_VIDEO_ENCODER_BACKEND", "auto")
                )
            )
            if trial.preview
            else None
        )
        camera = GpuCamera(config, video_config=video)

    spec = FrameSpec(
        config.output_width,
        config.output_height,
        FrameFormat.NV12_NVMM,
        MemoryType.NVMM,
    )
    runner = (
        MeasuredRunner(make_runner(model, cache, require_cached_engine=True))
        if trial.inference
        else None
    )
    inference = None
    if runner is not None:
        assert isinstance(camera, GpuCamera)
        inference = InferenceConsumer(
            camera.subscribe_latest("mcp-benchmark-inference"),
            runner,
            prepared_spec=spec,
        )
        runner.consumer = inference

    @asynccontextmanager
    async def lifespan() -> AsyncIterator[None]:
        """Publish readiness only after the selected components are running."""
        async with AsyncExitStack() as stack:
            stack.callback(camera.stop)
            engine_sha256 = None
            if runner is not None and inference is not None:
                stack.callback(inference.stop)
                runner.prepare(spec)
                engine_sha256 = model_digest(runner.runner.engine_cache_path)
            camera.start()
            if inference is not None:
                inference.start()

            preview = None
            port = None
            if trial.preview:
                assert isinstance(camera, GpuCamera)
                path = Path(
                    stack.enter_context(TemporaryDirectory(prefix="imx-mcp-hls-"))
                )
                preview = ProductionPreviewServer(
                    camera,
                    ProductionPreviewConfig(
                        transport=PreviewTransport.HLS, hls_directory=path
                    ),
                )
                stack.callback(preview.stop)
                preview.start()
                listener = stack.enter_context(socket.socket())
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
                await stack.enter_async_context(
                    _http_preview(
                        create_production_preview_app(preview, manage_server=False),
                        listener,
                    )
                )

            with fail_after(15):
                while not camera.stats().has_published_frame or (
                    inference is not None
                    and (not inference.healthy or inference.processed_frames == 0)
                ):
                    await asyncio.sleep(0.05)

            async with create_task_group() as tasks:
                tasks.start_soon(measure, directory, camera, inference, runner, preview)
                temporary = directory / "ready.tmp"
                temporary.write_text(
                    json.dumps(
                        {
                            "port": port,
                            "pid": os.getpid(),
                            "engine_sha256": engine_sha256,
                        }
                    )
                )
                temporary.replace(directory / "ready.json")
                try:
                    yield
                finally:
                    tasks.cancel_scope.cancel()

    if trial.mcp:
        serializer = (
            InferencePayloadSerializer(
                source_id="mcp-benchmark-worker",
                model_id="benchmark-model",
                payload_schema="tensor-metadata/1",
                mapper=map_tensor_metadata,
            )
            if inference is not None
            else None
        )
        await serve_local_stdio(
            camera,
            lifespan=lifespan(),
            enable_snapshot=trial.jpeg,
            inference=inference,
            inference_serializer=serializer,
            raw_capture_sequence=True,
        )
    else:
        async with lifespan():
            while not (directory / "stop").exists():
                await asyncio.sleep(0.05)
    (directory / "closed").touch()


if __name__ == "__main__":
    output, onnx_path, engine_cache = map(Path, sys.argv[1:])
    profile = Trial(**json.loads((output / "trial.json").read_text()))
    asyncio.run(run(output, profile, onnx_path, engine_cache))
