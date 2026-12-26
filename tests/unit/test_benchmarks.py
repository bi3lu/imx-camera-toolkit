"""Unit tests for deterministic benchmark helpers."""

from __future__ import annotations

import io
import json
import time
from contextlib import redirect_stdout
from types import SimpleNamespace

import pytest

from imx_camera_toolkit._internal import benchmarks, cli
from imx_camera_toolkit._internal.benchmarks import (
    benchmark_camera_capture,
    benchmark_capture,
    benchmark_cpu_capture,
    benchmark_cpu_capture_jpeg,
    benchmark_cpu_capture_model,
    benchmark_gpu_capture,
    benchmark_streaming,
)
from imx_camera_toolkit._internal.camera.camera import CameraTimeoutError
from imx_camera_toolkit._internal.camera.config import CameraConfig
from imx_camera_toolkit._internal.camera.models import CameraStats, Frame, GpuFrame
from imx_camera_toolkit._internal.consumers.latest import LatestFrameHub
from imx_camera_toolkit._internal.telemetry import TegrastatsSampler
from imx_camera_toolkit._internal.testing import mock_gpu_frame


class _FakePhysicalCamera:
    """Deterministic BGR camera for hardware-benchmark control-flow tests."""

    configurations: list[CameraConfig] = []

    def __init__(self, config: CameraConfig) -> None:
        """Retain the requested preview mode and initialize one latest slot."""
        self.config = config
        self.sequence = 0
        self.frame: Frame | None = None
        self.configurations.append(config)

    def __enter__(self) -> _FakePhysicalCamera:
        """Return this already available synthetic camera."""
        return self

    def __exit__(self, *_: object) -> None:
        """Release no external resources."""

    def stats(self) -> CameraStats:
        """Return counters matching frames produced so far."""
        return CameraStats(
            captured_frames=self.sequence,
            dropped_frames=0,
            capture_fps=0.0,
            last_frame_timestamp_ns=(
                self.frame.timestamp_ns if self.frame is not None else None
            ),
            recovery_count=0,
            consecutive_failures=0,
            running=True,
        )

    def wait_for_raw_frame(
        self,
        previous_frame_number: int,
        *,
        timeout: float,
    ) -> tuple[int, object]:
        """Publish one distinct synthetic BGR image per request."""
        assert timeout > 0
        assert previous_frame_number < self.sequence + 1
        self.sequence += 1
        image = bytearray((self.sequence % 256,))
        self.frame = Frame(
            image=image,
            sequence=self.sequence,
            timestamp_ns=time.monotonic_ns(),
            capture_timestamp_ns=None,
            width=1,
            height=1,
            format="BGR",
        )
        return self.sequence, image

    def latest_frame(self, *, copy: bool) -> Frame | None:
        """Return the synthetic latest frame without another API copy."""
        assert copy is False
        return self.frame


class _FakeResourceSampler:
    """Return deterministic Jetson GPU utilization without tegrastats."""

    def __init__(self, gpu_percent: float = 37.5) -> None:
        self.gpu_percent = gpu_percent
        self.started = False

    def start(self) -> None:
        """Record benchmark sampling startup."""
        self.started = True

    def stop(self) -> float:
        """Return one deterministic aggregate."""
        assert self.started
        self.started = False
        return self.gpu_percent


class _FakeGpuSubscription:
    """Drive the real latest slot at deterministic receive boundaries."""

    def __init__(self, camera: _FakeGpuCamera) -> None:
        self.camera = camera
        self.slot = camera.hub.subscribe("benchmark-gpu")
        self.waits: list[float] = []
        self.leases: list[GpuFrame] = []

    def receive(self, timeout: float) -> GpuFrame | None:
        """Deliver pending work or simulate the next camera tick."""
        self.waits.append(timeout)
        frame = self.slot.receive(0)
        if frame is None and self.camera.mode == "in-flight":
            self.camera.mode = "fresh"
            self.camera.publish(already_counted=True)
        elif frame is None and self.camera.mode != "timeout":
            self.camera.publish()
        if frame is None:
            frame = self.slot.receive(0)
        if frame is not None:
            self.leases.append(frame)
        self.camera.now_ns += 1_000_000
        return frame


class _FakeGpuCamera:
    """Simulate capture accounting before independent hub publication."""

    def __init__(self, config: CameraConfig, mode: str = "fresh") -> None:
        self.config = config
        self.mode = mode
        self.sequence = 0
        self.now_ns = time.monotonic_ns()
        self.drops = 0
        self.snapshots: list[int] = []
        self.hub = LatestFrameHub[GpuFrame](
            retain=lambda frame: frame.retain(), release=lambda frame: frame.release()
        )
        self.subscription = _FakeGpuSubscription(self)

    def publish(self, *, already_counted: bool = False) -> None:
        """Complete one source read and publish its retained leases."""
        if not already_counted:
            self.sequence += 1
        frame = mock_gpu_frame(
            object(), sequence=self.sequence, timestamp_ns=self.now_ns
        )
        self.hub.publish(frame)
        frame.release()

    def subscribe_latest(self, name: str) -> _FakeGpuSubscription:
        """Return the benchmark's independent latest-frame slot."""
        assert name == self.subscription.slot.name
        return self.subscription

    def __enter__(self) -> _FakeGpuCamera:
        """Optionally start with a captured frame before the first snapshot."""
        if self.mode == "in-flight":
            self.sequence += 1
        elif self.mode in {"pending", "timeout"}:
            self.publish()
        return self

    def __exit__(self, *_: object) -> None:
        """Release retained hub and pending leases."""
        self.hub.close()

    def stats(self) -> CameraStats:
        """Expose counts independently of delivery to the consumer."""
        self.snapshots.append(self.sequence)
        return CameraStats(
            captured_frames=self.sequence,
            dropped_frames=self.drops,
            capture_fps=30.0,
            last_frame_timestamp_ns=None,
            recovery_count=0,
            consecutive_failures=0,
            running=True,
        )


@pytest.mark.benchmark
def test_capture_benchmark_reports_throughput() -> None:
    """Capture benchmark must report every requested synthetic frame."""
    result = benchmark_capture(10)

    assert result.frames == 10
    assert result.frames_per_second > 0


@pytest.mark.benchmark
def test_streaming_benchmark_reports_throughput() -> None:
    """Streaming benchmark must frame every requested synthetic frame."""
    result = benchmark_streaming(10)

    assert result.frames == 10
    assert result.frames_per_second > 0


def test_cpu_benchmarks_cover_capture_jpeg_and_application_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All CPU modes must share capture while preserving their distinct cost."""
    _FakePhysicalCamera.configurations.clear()
    monkeypatch.setattr(benchmarks, "Camera", _FakePhysicalCamera)
    modeled_images: list[object] = []

    capture = benchmark_cpu_capture(frames=3)
    jpeg = benchmark_cpu_capture_jpeg(frames=3)
    model = benchmark_cpu_capture_model(modeled_images.append, frames=3)

    assert capture.name == "camera-raw"
    assert jpeg.name == "camera-preview"
    assert model.name == "camera-cpu-model"
    assert [config.enable_preview for config in _FakePhysicalCamera.configurations] == [
        False,
        True,
        False,
    ]
    assert modeled_images == [bytearray((1,)), bytearray((2,)), bytearray((3,))]


def test_camera_benchmark_reports_latency_cpu_gpu_and_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Physical reports must contain deployable resource and latency fields."""
    monkeypatch.setattr(benchmarks, "Camera", _FakePhysicalCamera)
    sampler = _FakeResourceSampler()

    result = benchmark_camera_capture(
        frames=3,
        config=CameraConfig(output_width=1280, output_height=720),
        resource_sampler=sampler,
    )

    assert result.mean_latency_ms >= 0
    assert result.p95_latency_ms >= result.mean_latency_ms
    assert result.process_cpu_percent >= 0
    assert result.gpu_utilization_percent == 37.5
    assert (result.width, result.height) == (1280, 720)
    assert result.backend == "cpu"


@pytest.mark.parametrize(
    ("mode", "initial"), [("fresh", 0), ("pending", 1), ("in-flight", 1)]
)
def test_gpu_benchmark_window(
    monkeypatch: pytest.MonkeyPatch, mode: str, initial: int
) -> None:
    """Exclude startup reads even when hub publication races the snapshot."""
    camera = _FakeGpuCamera(CameraConfig(output_width=1920, output_height=1080), mode)
    camera.now_ns = 0
    monkeypatch.setattr(benchmarks, "GpuCamera", lambda config: camera)
    monkeypatch.setattr(
        benchmarks,
        "time",
        SimpleNamespace(
            monotonic_ns=lambda: camera.now_ns,
            monotonic=lambda: camera.now_ns / 1e9,
            process_time=lambda: camera.now_ns / 2e9,
        ),
    )
    consumed: list[int] = []

    def consume(frame: GpuFrame) -> None:
        """Simulate a synchronous consumer with a known processing cost."""
        assert frame.valid
        consumed.append(frame.sequence)
        camera.now_ns += frame.sequence * 1_000_000

    result = benchmark_gpu_capture(
        frames=3,
        config=camera.config,
        consumer=consume,
        resource_sampler=_FakeResourceSampler(62.5),
    )

    assert consumed == [initial + 1, initial + 2, initial + 3]
    assert camera.snapshots == [initial, initial + 3]
    assert result.frames == result.captured_frames == 3
    assert result.dropped_frames == 0
    assert result.duration_seconds == pytest.approx((9 + 4 * initial) / 1000)
    assert result.frames_per_second == pytest.approx(3 / result.duration_seconds)
    assert result.mean_latency_ms == 3 + initial
    assert result.p95_latency_ms == 4 + initial
    assert result.process_cpu_percent == pytest.approx(50)
    assert result.gpu_utilization_percent == 62.5
    assert (result.width, result.height, result.backend) == (1920, 1080, "gpu")
    assert all(not frame.valid for frame in camera.subscription.leases)


def test_gpu_benchmark_slow_consumer(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Keep replacements and a final unread capture separate from source drops."""
    camera = _FakeGpuCamera(CameraConfig(), "pending")
    monkeypatch.setattr(benchmarks, "GpuCamera", lambda config: camera)
    consumed: list[int] = []

    def consume(frame: GpuFrame) -> None:
        """Interleave publications while a received lease is in use."""
        consumed.append(frame.sequence)
        camera.publish()
        if len(consumed) == 1:
            camera.publish()
            camera.drops += 1
        assert frame.valid

    with caplog.at_level("INFO", logger=benchmarks.__name__):
        result = benchmark_gpu_capture(
            2, consumer=consume, resource_sampler=_FakeResourceSampler()
        )

    assert consumed == [2, 4]
    assert camera.snapshots == [1, 5]
    assert result.frames == 2 and result.captured_frames == 4
    assert result.dropped_frames == 1
    assert camera.subscription.slot.dropped_frames == 1
    assert "initial=1 first=2 last=4 final=5 received=2 source_drops=1" in caplog.text
    assert all(not frame.valid for frame in camera.subscription.leases)


@pytest.mark.parametrize("mode", ["timeout", "error"])
def test_gpu_benchmark_failure_cleanup(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Release leases and stop sampling on timeout or consumer failure."""
    camera = _FakeGpuCamera(CameraConfig(), mode)
    camera.now_ns = 0
    monkeypatch.setattr(benchmarks, "GpuCamera", lambda config: camera)
    monkeypatch.setattr(
        benchmarks,
        "time",
        SimpleNamespace(
            monotonic_ns=lambda: camera.now_ns,
            monotonic=lambda: camera.now_ns / 1e9,
            process_time=time.process_time,
        ),
    )
    sampler = _FakeResourceSampler()

    def fail(frame: GpuFrame) -> None:
        """Fail after receipt while the lease is still valid."""
        assert frame.valid
        raise RuntimeError("consumer failed")

    with pytest.raises(CameraTimeoutError if mode == "timeout" else RuntimeError):
        benchmark_gpu_capture(1, timeout=0.01, consumer=fail, resource_sampler=sampler)
    if mode == "timeout":
        assert camera.subscription.waits == pytest.approx([0.01, 0.009])
    assert camera.hub.closed and not sampler.started
    assert len(camera.subscription.leases) == 1
    assert not camera.subscription.leases[0].valid


def test_jetson_benchmark_json_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the workflow command and Python stdout capture with host doubles."""
    monkeypatch.setattr(benchmarks, "Camera", _FakePhysicalCamera)
    monkeypatch.setattr(
        benchmarks, "GpuCamera", lambda config: _FakeGpuCamera(config, "pending")
    )
    monkeypatch.setattr(benchmarks, "TegrastatsSampler", _FakeResourceSampler)
    output = io.StringIO()
    with redirect_stdout(output):
        status = cli.main(
            [
                "benchmark",
                "jetson",
                "--resolution",
                "all",
                "--backend",
                "all",
                "--sensor-id",
                "0",
                "--frames",
                "300",
                "--fps",
                "30",
                "--json",
            ]
        )
    assert status == 0
    rows = json.loads(output.getvalue())
    assert isinstance(rows, list) and len(rows) == 4
    assert {(r["backend"], r["width"], r["height"]) for r in rows} == {
        (backend, width, height)
        for backend in ("cpu", "gpu")
        for width, height in ((1280, 720), (1920, 1080))
    }
    for row in rows:
        assert row["frames"] == row["captured_frames"] == 300
        assert row["dropped_frames"] == 0
        assert row["frames_per_second"] == pytest.approx(300 / row["duration_seconds"])
        assert row["gpu_utilization_percent"] == 37.5


def test_tegrastats_parser_accepts_jetpack_gr3d_output() -> None:
    """GPU sampling must parse documented Jetson utilization fields."""
    line = "RAM 1000/8000MB GR3D_FREQ 42%@624 EMC_FREQ 1%@1600"

    assert TegrastatsSampler.parse_gpu_percent(line) == 42.0
    assert TegrastatsSampler.parse_gpu_percent("RAM 1000/8000MB") is None


def test_cpu_model_benchmark_rejects_incompatible_options() -> None:
    """CPU model and JPEG costs must remain independently measurable."""
    with pytest.raises(ValueError, match="separate"):
        benchmarks.benchmark_camera_capture(
            frames=1,
            preview=True,
            model=lambda image: image,
        )
