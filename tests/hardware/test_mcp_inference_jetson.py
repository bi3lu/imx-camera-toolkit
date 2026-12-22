"""Opt-in physical regression trials for the shared MCP inference workflow."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict, replace
from functools import partial
from importlib import import_module
from importlib.metadata import version
from math import ceil
from pathlib import Path
from statistics import median
from time import monotonic_ns
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from anyio import create_task_group, fail_after

from tests.hardware.browser_playback import observe_playback
from tests.hardware.mcp_inference_benchmark_app import Trial, model_digest, model_shape

if TYPE_CHECKING:
    from mcp import Client
    from mcp_types import CallToolResult

_ROOT = Path(__file__).resolve().parents[2]
_DEMO = _ROOT / "examples/mcp_inference_app.py"
_APP_COMMAND = [sys.executable, "-m", "tests.hardware.mcp_inference_benchmark_app"]
_LIMITS = {
    "minimum_capture_fps": 27.0,
    "minimum_encode_fps": 25.0,
    "capture_fps_loss_pct": 5.0,
    "encode_fps_loss_pct": 5.0,
    "inference_fps_loss_pct": 5.0,
    "capture_drop_delta_pp": 1.0,
    "consumer_drop_delta_pp": 5.0,
    "latency_growth_pct": 15.0,
    "latency_allowance_ms": 2.0,
    "matched_rss_delta_kib": 64 * 1024,
    "soak_rss_growth_kib": 32 * 1024,
    "soak_fd_growth": 2,
    "matched_initial_temperature_delta_c": 5.0,
}
_TOOL_P95_MS = {
    "camera_status": 100,
    "camera_snapshot": 1000,
    "inference_status": 100,
    "inference_latest": 300,
}
_RATE = {
    "camera_status": 5,
    "camera_snapshot": 1,
    "inference_status": 2,
    "inference_latest": 5,
}

pytestmark = pytest.mark.hardware


@pytest.fixture
def jetson() -> tuple[Path, Path, Path]:
    """Require an explicit hardware opt-in and a fresh artifact directory."""
    if os.getenv("IMX_MCP_INFERENCE_HARDWARE") != "1":
        pytest.skip("set IMX_MCP_INFERENCE_HARDWARE=1 on the physical Jetson")
    assert os.environ["IMX_CAMERA_SENSOR"] in {"IMX219", "IMX477"}
    model = Path(os.environ["IMX_TENSORRT_ONNX"]).resolve(strict=True)
    assert model.is_file() and model.suffix.lower() == ".onnx"
    evidence = Path(os.environ["IMX_MCP_EVIDENCE_DIR"]).resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    cache = (evidence.parent / "mcp-jetson-engine-cache").resolve()
    assert shutil.which("tegrastats"), "tegrastats is required for GPU telemetry"
    import_module("tensorrt")
    return model, evidence, cache


def write_json(path: Path, data: object) -> None:
    """Publish complete JSON so another process never reads a partial file."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
    temporary.replace(path)


async def wait_file(path: Path, timeout: float) -> Any:
    """Read a readiness or result file within the given deadline."""
    with fail_after(timeout):
        while not path.exists():
            await asyncio.sleep(0.05)
    return json.loads(path.read_text())


@asynccontextmanager
async def baseline_process(command: list[str], output: Path) -> AsyncIterator[None]:
    """Run the uninstrumented-by-MCP baseline and bound process cleanup."""
    from mcp.client.stdio import get_default_environment

    with (output / "server.log").open("w") as log:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=_ROOT,
            stdout=log,
            stderr=log,
            env=get_default_environment() | child_environment(),
        )
        try:
            yield
        finally:
            (output / "stop").touch()
            try:
                await asyncio.wait_for(process.wait(), timeout=5)
            except asyncio.TimeoutError:
                process.kill()
                await asyncio.wait_for(process.wait(), timeout=3)
        assert process.returncode == 0, f"see {output / 'server.log'}"


def child_environment() -> dict[str, str]:
    """Pass the benchmark profile, temporary directory and JetPack runtime settings."""
    return {
        key: value
        for key, value in os.environ.items()
        if key.startswith(("IMX_MCP_", "GST_"))
        or key
        in {
            "IMX_CAMERA_SENSOR_ID",
            "IMX_VIDEO_ENCODER_BACKEND",
            "LD_LIBRARY_PATH",
            "TMPDIR",
        }
    }


@asynccontextmanager
async def sdk_process(command: list[str], output: Path) -> AsyncIterator[Client]:
    """Use SDK stdio with per-process diagnostics and no client cache."""
    from mcp import Client, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(
        command=command[0], args=command[1:], cwd=_ROOT, env=child_environment()
    )
    started = monotonic_ns()
    with (output / "server.log").open("x") as log:
        async with AsyncExitStack() as stack:
            initialized = False
            try:
                client = await stack.enter_async_context(
                    Client(
                        stdio_client(server, errlog=log),
                        cache=None,
                        read_timeout_seconds=240,
                    )
                )
                assert client.protocol_version == "2026-07-28"
                initialized = True
            finally:
                write_json(
                    output / "initialize.json",
                    {
                        "initialize_ns": monotonic_ns() - started,
                        "initialized": initialized,
                    },
                )
            yield client


def tool_outcome(result: CallToolResult) -> str:
    """Extract a stable response classification while discarding any payload."""
    if not result.is_error:
        return "ok"
    from mcp_types import TextContent

    (block,) = result.content
    assert isinstance(block, TextContent)
    error = json.loads(block.text)
    code = str(error["code"])
    if code == "snapshot_unavailable":
        code += ":" + str(error["details"]["reason"])
    return code


class HLSReader:
    """Fetch bounded current HLS assets from one loopback production session."""

    def __init__(self, http: httpx.AsyncClient, base: str) -> None:
        """Track fetched segments without persisting video or accumulating names."""
        self.http = http
        self.base = base
        self.session: dict[str, str] = {}
        self.seen: deque[str] = deque(maxlen=16)
        self.segments = 0
        self.bytes = 0
        self.missing = 0
        self.playlist_bytes = 0
        self.polls = 0
        self.media_polls = 0

    @staticmethod
    def checked_body(response: httpx.Response) -> bytes:
        """Require one complete uncompressed asset with its declared byte count."""
        body = response.raise_for_status().content
        assert response.status_code == 200 and body
        assert response.headers.get("content-length") == str(
            len(body)
        ), "HLS length mismatch"
        return body

    async def open(self) -> None:
        """Create one HLS session."""
        response = await self.http.post(self.base + "/api/preview/session")
        self.session = response.raise_for_status().json()
        assert self.session["transport"] == "hls"

    async def close(self) -> None:
        """Release the session before its owning process exits."""
        response = await self.http.delete(
            self.base + "/api/preview/session/" + self.session["client_id"]
        )
        response.raise_for_status()

    async def poll(self) -> bytes:
        """Fetch new segments in playlist order and return the latest in memory."""
        playlist = self.base + self.session["playlist_url"]
        self.polls += 1
        response = await self.http.get(playlist)
        if response.status_code == 404:
            if self.seen:
                self.missing += 1
            return b""
        self.playlist_bytes += len(self.checked_body(response))
        segments = [
            line.strip()
            for line in response.raise_for_status().text.splitlines()
            if line.strip() and not line.startswith("#")
        ]
        latest = b""
        for name in segments:
            assert re.fullmatch(r"segment[0-9]{5}\.ts", name), name
            if name not in self.seen:
                segment = await self.http.get(playlist.rsplit("/", 1)[0] + "/" + name)
                self.seen.append(name)
                if segment.status_code == 404:
                    self.missing += 1
                    continue
                latest = self.checked_body(segment)
                assert latest and latest[0] == 0x47
                self.segments += 1
                self.bytes += len(latest)
        if latest:
            self.media_polls += 1
        return latest

    async def wait_media(self) -> bytes:
        """Wait for real HLS traffic before starting a measurement window."""
        with fail_after(15):
            while True:
                data = await self.poll()
                if data:
                    return data
                await asyncio.sleep(0.25)


async def periodic(
    start: int, stop: int, rate: int, operation: Callable[[], Awaitable[None]]
) -> None:
    """Offer calls at fixed cadence without replaying missed slots as bursts."""
    index = 0
    while True:
        target = start + index * 1_000_000_000 // rate
        if target >= stop:
            return
        await asyncio.sleep(max(0.0, (target - monotonic_ns()) / 1e9))
        if monotonic_ns() >= stop:
            return
        await operation()
        index = max(index + 1, (monotonic_ns() - start) * rate // 1_000_000_000 + 1)


def p95(samples: list[float]) -> float:
    """Return the nearest-rank p95 for a nonempty sample."""
    return sorted(samples)[ceil(len(samples) * 0.95) - 1]


def histogram_p95(histogram: dict[str, Any]) -> float | None:
    """Read the recorded p95 upper bound, with explicit timing overflow."""
    rank = ceil(histogram["count"] * 0.95)
    if rank == 0:
        return None
    count = 0
    for bound, frequency in sorted(
        (int(key), value) for key, value in histogram["upper_bound_ms"].items()
    ):
        count += frequency
        if count >= rank:
            return float(bound)
    raise AssertionError("incomplete timing histogram")


async def timed_call(
    client: Client, tool: str, calls: dict[str, list[tuple[float, str]]]
) -> None:
    """Record client-observed latency and outcome for one real SDK call."""
    args = (
        {"wait_ms": 500, "max_age_ms": 2000}
        if tool == "camera_snapshot"
        else {"max_age_ms": 2000} if tool == "inference_latest" else {}
    )
    now = monotonic_ns()
    result = await client.call_tool(tool, args)
    elapsed_ms = (monotonic_ns() - now) / 1e6
    outcome = tool_outcome(result)
    body = result.structured_content
    if outcome == "ok":
        assert body is not None
        if tool == "camera_status" and body["state"] != "ready":
            outcome = "camera_not_ready"
        if tool == "inference_status" and body["state"] != "running":
            outcome = "worker_not_running"
        if tool == "camera_snapshot":
            from mcp_types import ImageContent

            assert body["mime_type"] == "image/jpeg"
            assert body["sequence_domain"] == "jpeg_publication"
            assert 0 <= body["age_ms"] <= 2000
            assert 0 < body["jpeg_bytes"] <= 524_288
            assert len(result.content) == 2
            assert isinstance(result.content[1], ImageContent)
        if tool == "inference_latest":
            assert body["sequence_domain"] == "raw_capture"
            assert body["snapshot_correlation"] == "unknown"
            assert body["age_ms"] <= 2000
            assert body["payload"]["output_count"] > 0
    calls.setdefault(tool, []).append((elapsed_ms, outcome))


async def decode_frame(ffmpeg: str, media: bytes) -> tuple[bool, bytes]:
    """Decode one in-memory HLS frame and bound the decoder lifetime."""
    decoder = await asyncio.create_subprocess_exec(
        ffmpeg,
        "-v",
        "error",
        "-f",
        "mpegts",
        "-i",
        "pipe:0",
        "-map",
        "0:v:0",
        "-frames:v",
        "1",
        "-f",
        "framehash",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        decoded, errors = await asyncio.wait_for(decoder.communicate(media), timeout=10)
    finally:
        if decoder.returncode is None:
            decoder.kill()
            await decoder.wait()
    frame_decoded = decoder.returncode == 0 and any(
        line.startswith(b"0,") for line in decoded.splitlines()
    )
    return frame_decoded, errors


async def run_trial(
    directory: Path,
    trial: Trial,
    model: Path,
    cache: Path,
    seconds: int,
    *,
    overload: bool = False,
) -> dict[str, Any]:
    """Run one complete trial and flush its evidence before judging thresholds."""
    directory.mkdir()
    started = monotonic_ns()
    journal = directory / "resources.jsonl"
    try:
        report = await _measure_trial(
            directory, trial, model, cache, seconds, overload=overload
        )
        assert report["resources"]
        assert [
            json.loads(line) for line in journal.read_text().splitlines()
        ] == report["resources"]
        return report
    except BaseException as error:
        last = None
        if journal.exists():
            for line in journal.read_text().splitlines():
                try:
                    last = json.loads(line)
                except json.JSONDecodeError:
                    break
        write_json(
            directory / "abort.json",
            {
                "error_type": type(error).__name__,
                "elapsed_seconds": (monotonic_ns() - started) / 1e9,
                "last_sample": last,
            },
        )
        raise


async def _measure_trial(
    directory: Path,
    trial: Trial,
    model: Path,
    cache: Path,
    seconds: int,
    *,
    overload: bool,
) -> dict[str, Any]:
    """Collect one isolated process window and its transport diagnostics."""
    ffmpeg = None
    if trial.preview:
        ffmpeg = shutil.which("ffmpeg")
        assert ffmpeg, "install ffmpeg to verify actual HLS decoding"
    write_json(directory / "trial.json", {**asdict(trial)})
    command = [*_APP_COMMAND, str(directory), str(model), str(cache)]
    calls: dict[str, list[tuple[float, str]]] = {}
    reader = None
    first_media = last_media = b""
    decoded: dict[str, bool] = {}
    after_overload = None
    recovery_ms = None
    if trial.inference:
        await asyncio.to_thread(
            prepare_demo, directory, demo_arguments(model, cache, 8000, "hls")
        )
    launched = monotonic_ns()
    try:
        async with AsyncExitStack() as stack:
            client = None
            if trial.mcp:
                client = await stack.enter_async_context(
                    sdk_process(command, directory)
                )
                expected = {"camera_status", "camera_capabilities"}
                if trial.jpeg:
                    expected.add("camera_snapshot")
                if trial.inference:
                    expected.update({"inference_status", "inference_latest"})
                assert {
                    tool.name for tool in (await client.list_tools()).tools
                } == expected
                client.read_timeout_seconds = 2
            else:
                await stack.enter_async_context(baseline_process(command, directory))

            ready = await wait_file(directory / "ready.json", 240)
            ready_ms = (monotonic_ns() - launched) / 1e6
            if trial.recover_capture:
                assert client is not None
                with fail_after(15):
                    triggered = monotonic_ns()
                    (directory / "inject").touch()
                    while not (directory / "recovered").exists():
                        await asyncio.sleep(0.02)
                    await timed_call(client, "camera_snapshot", calls)
                    assert calls["camera_snapshot"][-1][1] == "ok"
                    recovery_ms = (monotonic_ns() - triggered) / 1e6
                    calls.clear()
            if trial.preview:
                http = await stack.enter_async_context(
                    httpx.AsyncClient(timeout=2.0, trust_env=False)
                )
                reader = HLSReader(http, f"http://127.0.0.1:{ready['port']}")
                await reader.open()
                stack.push_async_callback(reader.close)
                await reader.wait_media()
                assert not reader.missing, "missing HLS segment during warmup"
                reader.segments = reader.bytes = reader.playlist_bytes = 0
                reader.polls = reader.media_polls = 0

            start = monotonic_ns() + 500_000_000
            stop = start + seconds * 1_000_000_000
            write_json(directory / "start.json", [start, stop])
            work: list[tuple[int, Callable[[], Awaitable[None]]]] = []
            if client is not None:
                with_client = client

                async def batch() -> None:
                    """Exercise the limiter without exceeding eight in-flight requests."""
                    async with create_task_group() as requests:
                        for _ in range(4):
                            requests.start_soon(
                                timed_call, with_client, "inference_latest", calls
                            )

                if overload:
                    work.append((15, batch))
                else:
                    for name, rate in _RATE.items():
                        if name.startswith("inference_") and not trial.inference:
                            continue
                        if name == "camera_snapshot" and not trial.jpeg:
                            continue
                        work.append(
                            (rate, partial(timed_call, with_client, name, calls))
                        )

            if reader is not None:
                preview_client = reader

                async def fetch() -> None:
                    """Keep one HLS session delivering throughout the window."""
                    nonlocal first_media, last_media
                    media = await preview_client.poll()
                    if media:
                        if not first_media:
                            first_media = media
                        else:
                            last_media = media

                work.append((4, fetch))

            with fail_after(seconds + 8):
                async with create_task_group() as workload:
                    for rate, operation in work:
                        workload.start_soon(periodic, start, stop, rate, operation)
            window = await wait_file(
                directory / "window.json", seconds + 8 if not work else 8
            )
            if overload:
                assert client is not None
                await asyncio.sleep(0.4)
                probe: dict[str, list[tuple[float, str]]] = {}
                await timed_call(client, "camera_status", probe)
                after_overload = probe["camera_status"][0][1]

        if ffmpeg is not None:
            for label, payload in (("first", first_media), ("last", last_media)):
                decoded[label] = False
                if payload:
                    decoded[label], errors = await decode_frame(ffmpeg, payload)
                    if errors:
                        (directory / f"decoder-{label}.log").write_bytes(errors)
    finally:
        closed = (directory / "closed").exists()
        transport = {
            "delivery": (
                None
                if reader is None
                else {
                    "polls": reader.polls,
                    "media_polls": reader.media_polls,
                    "playlist_bytes": reader.playlist_bytes,
                    "segments": reader.segments,
                    "bytes": reader.bytes,
                    "missing": reader.missing,
                    "decoded": decoded,
                }
            ),
            "calls": calls,
            "post_overload_status": after_overload,
            "clean_shutdown": closed,
            "recovery_ms": recovery_ms,
        }
        write_json(directory / "transport.json", transport)
    assert closed, f"{directory}: application did not exit cleanly"
    report: dict[str, Any] = {
        "ready_ms": ready_ms,
        "pid": ready["pid"],
        "engine_sha256": ready["engine_sha256"],
        **window,
        **transport,
        "profile": asdict(trial),
    }
    return report


def summary(report: dict[str, Any]) -> dict[str, Any]:
    """Derive interval-normalized counts from process-local snapshots."""
    first, last = report["start"], report["stop"]
    start_camera, stop_camera = first["camera"], last["camera"]
    elapsed = (last["at_ns"] - first["at_ns"]) / 1e9
    captured = stop_camera["captured_frames"] - start_camera["captured_frames"]
    drops = stop_camera["dropped_frames"] - start_camera["dropped_frames"]
    prior_drops = dict(start_camera["consumer_dropped_frames"])
    consumers = {
        name: value - prior_drops.get(name, 0)
        for name, value in stop_camera["consumer_dropped_frames"]
    }
    stage_means = {}
    for stage, current in stop_camera["pipeline"].items():
        previous = start_camera["pipeline"][stage]
        count = current["samples"] - previous["samples"]
        if count:
            stage_means[stage] = (
                (current["total_duration_ns"] - previous["total_duration_ns"])
                / count
                / 1e6
            )
    output: dict[str, Any] = {
        "elapsed_seconds": elapsed,
        "pid": report["pid"],
        "engine_sha256": report["engine_sha256"],
        "resource_span_seconds": (
            report["resources"][-1]["at_ns"] - report["resources"][0]["at_ns"]
        )
        / 1e9,
        "post_overload_status": report["post_overload_status"],
        "capture_fps": captured / elapsed,
        "jpeg_fps": (last["jpeg_frames"] - first["jpeg_frames"]) / elapsed,
        "capture_drop_pct": 100 * drops / max(1, captured + drops),
        "recoveries": stop_camera["recovery_count"] - start_camera["recovery_count"],
        "capture_state": stop_camera["state"],
        "capture_consumer_drops": consumers,
        "capture_consumer_drop_pct": {
            name: 100 * value / max(1, captured) for name, value in consumers.items()
        },
        "pipeline_mean_ms": stage_means,
        "cpu_percent_one_core": 100
        * (last["process_cpu_seconds"] - first["process_cpu_seconds"])
        / elapsed,
        "gpu_percent": report["device_gpu_percent"],
        "rss_peak_kib": max(sample["rss_kib"] for sample in report["resources"]),
        "tools": {
            tool: {
                "count": len(samples),
                "calls_per_second": len(samples) / elapsed,
                "p50_ms": sorted(t for t, _ in samples)[(len(samples) - 1) // 2],
                "p95_ms": p95([t for t, _ in samples]),
                "outcomes": dict(Counter(outcome for _, outcome in samples)),
            }
            for tool, samples in report["calls"].items()
        },
    }
    if "preview" in last:
        old, new = first["preview"], last["preview"]
        output["encode_fps"] = (
            new["encode"]["encoded_frames"] - old["encode"]["encoded_frames"]
        ) / elapsed
        output["encoder"] = new["encoder_backend"]
        output["preview_delivery"] = report["delivery"]
        (old_client,) = old["clients"]
        (new_client,) = new["clients"]
        pushed = new_client["frames_pushed"] - old_client["frames_pushed"]
        skipped = new_client["dropped_frames"] - old_client["dropped_frames"]
        output["preview_drop_pct"] = 100 * skipped / max(1, pushed + skipped)
    if "runner" in last:
        runner, worker = last["runner"], last["worker"]
        processed = worker["processed_frames"] - first["worker"]["processed_frames"]
        skipped = worker["dropped_frames"] - first["worker"]["dropped_frames"]
        output.update(
            {
                "inference_fps": runner["inference"]["count"] / elapsed,
                "inference_drop_pct": 100 * skipped / max(1, processed + skipped),
                "inference_failures": worker["failed_frames"],
                "off_worker_calls": runner["off_worker_calls"],
                "duplicate_sequences": runner["duplicate_sequences"],
                "runner_completion_delta": runner["completed"]
                - worker["processed_frames"],
                "runner_in_flight": runner["calls"] - runner["completed"],
                "cache_hit": runner["cache_hit"],
            }
        )
        for stage in ("inference", "frame_to_result"):
            timing = runner[stage]
            output[stage + "_mean_ms"] = timing["mean_ms"]
            output[stage + "_p95_ms"] = histogram_p95(timing)
    return output


def check_trial(
    metrics: dict[str, Any], trial: Trial, seconds: int, *, overload: bool = False
) -> list[str]:
    """Classify each absolute gate and retain every failing metric name."""
    checks = {
        "window_duration": metrics["elapsed_seconds"] >= seconds - 0.1,
        "resource_span": metrics["resource_span_seconds"] >= seconds - 1,
        "capture_fps": metrics["capture_fps"] >= _LIMITS["minimum_capture_fps"],
        "capture_health": metrics["capture_state"] == "running"
        and metrics["recoveries"] == 0,
        "gpu_telemetry": metrics["gpu_percent"] is not None,
    }
    if trial.jpeg:
        checks["jpeg_publication"] = metrics["jpeg_fps"] > 0
    if trial.preview:
        delivery = metrics["preview_delivery"]
        checks["encode_fps"] = metrics["encode_fps"] >= _LIMITS["minimum_encode_fps"]
        checks["encoder_resolved"] = bool(metrics["encoder"])
        checks["active_hls"] = delivery["segments"] >= ceil(seconds / 2)
        checks["hls_decode"] = delivery["media_polls"] >= 2 and delivery["decoded"] == {
            "first": True,
            "last": True,
        }
        checks["hls_asset_errors"] = delivery["missing"] == 0
    if trial.inference:
        checks["warm_cache"] = metrics["cache_hit"] is True and bool(
            metrics["engine_sha256"]
        )
        checks["inference_health"] = (
            metrics["inference_fps"] > 0 and metrics["inference_failures"] == 0
        )
        checks["runner_worker_only"] = (
            metrics["off_worker_calls"] == metrics["duplicate_sequences"] == 0
            and abs(metrics["runner_completion_delta"]) <= 1
            and 0 <= metrics["runner_in_flight"] <= 1
        )
        checks["latency_histogram_range"] = (
            metrics["frame_to_result_p95_ms"] is not None
            and metrics["frame_to_result_p95_ms"] <= 5000
        )
    if overload:
        data = metrics["tools"].get("inference_latest", {})
        outcomes = data.get("outcomes", {})
        checks["post_overload_status"] = metrics["post_overload_status"] == "ok"
        checks["overload_offered_load"] = data.get("calls_per_second", 0) >= 45
        checks["overload_admission"] = (
            outcomes.get("rate_limited", 0) > 0
            and outcomes.get("ok", 0) > 0
            and set(outcomes) <= {"ok", "rate_limited"}
        )
        checks["overload_bounded_latency"] = data.get("p95_ms", float("inf")) <= 300
    elif trial.mcp:
        for tool, rate in _RATE.items():
            if tool.startswith("inference_") and not trial.inference:
                continue
            if tool == "camera_snapshot" and not trial.jpeg:
                continue
            data = metrics["tools"].get(tool, {})
            expected = (
                "snapshot_unavailable:timing_unavailable"
                if tool == "camera_snapshot" and trial.backend == "gpu"
                else "ok"
            )
            checks[tool + "_offered_load"] = (
                data.get("calls_per_second", 0) >= rate * 0.9
            )
            checks[tool + "_outcome"] = set(data.get("outcomes", {})) == {expected}
            checks[tool + "_p95"] = (
                data.get("p95_ms", float("inf")) <= _TOOL_P95_MS[tool]
            )
    return [name for name, passed in checks.items() if not passed]


def compare(
    baseline: dict[str, Any], loaded: dict[str, Any]
) -> tuple[dict[str, float], list[str]]:
    """Report matched deltas and apply the predeclared regression tolerances."""
    old, new = summary(baseline), summary(loaded)
    assert {**baseline["profile"], "mcp": True} == loaded["profile"]
    deltas: dict[str, float] = {}
    checks: dict[str, bool] = {}
    for metric in ("capture_fps", "encode_fps", "inference_fps"):
        if metric in old:
            before, after = old[metric], new[metric]
            if before > 0:
                loss = 100 * (before - after) / before
                deltas[metric + "_loss_pct"] = loss
                checks[metric] = loss <= _LIMITS[metric + "_loss_pct"]
            else:
                checks[metric] = False
    for metric in ("capture_drop_pct", "inference_drop_pct", "preview_drop_pct"):
        if metric in old:
            delta = new[metric] - old[metric]
            deltas[metric + "_delta_pp"] = delta
            limit = (
                "capture_drop_delta_pp"
                if metric == "capture_drop_pct"
                else "consumer_drop_delta_pp"
            )
            checks[metric] = delta <= _LIMITS[limit]
    for name in (
        old["capture_consumer_drop_pct"].keys()
        | new["capture_consumer_drop_pct"].keys()
    ):
        delta = new["capture_consumer_drop_pct"].get(name, 0) - old[
            "capture_consumer_drop_pct"
        ].get(name, 0)
        deltas[f"{name}_capture_consumer_drop_delta_pp"] = delta
        checks[f"{name}_capture_consumer_drops"] = (
            delta <= _LIMITS["consumer_drop_delta_pp"]
        )
    for stage in ("inference", "frame_to_result"):
        for statistic in ("mean", "p95"):
            metric = f"{stage}_{statistic}_ms"
            if metric in old:
                if old[metric] is None or new[metric] is None:
                    checks[metric] = False
                    continue
                delta = new[metric] - old[metric]
                deltas[metric + "_delta"] = delta
                allowance = max(
                    _LIMITS["latency_allowance_ms"],
                    old[metric] * _LIMITS["latency_growth_pct"] / 100,
                )
                checks[metric] = delta <= allowance
    if "encoder" in old:
        checks["same_encoder"] = old["encoder"] == new["encoder"]
    if "cache_hit" in old:
        checks["same_engine"] = old["engine_sha256"] == new["engine_sha256"]
        checks["warm_cache_in_both_trials"] = (
            old["cache_hit"] is new["cache_hit"] is True
        )
    rss = new["rss_peak_kib"] - old["rss_peak_kib"]
    deltas["rss_peak_delta_kib"] = rss
    checks["rss_delta"] = rss <= _LIMITS["matched_rss_delta_kib"]
    old_thermal = baseline["resources"][0]["thermal"]
    new_thermal = loaded["resources"][0]["thermal"]
    for sensor in old_thermal.keys() & new_thermal.keys():
        delta = (
            new_thermal[sensor]["millidegrees_c"]
            - old_thermal[sensor]["millidegrees_c"]
        ) / 1000
        deltas[f"{sensor}_initial_temperature_delta_c"] = delta
    thermal_deltas = [
        abs(value)
        for name, value in deltas.items()
        if name.endswith("_initial_temperature_delta_c")
    ]
    checks["matched_initial_temperature"] = (
        bool(thermal_deltas)
        and old_thermal.keys() == new_thermal.keys()
        and max(thermal_deltas) <= _LIMITS["matched_initial_temperature_delta_c"]
    )
    return deltas, [name for name, passed in checks.items() if not passed]


def describe_environment(model: Path | None) -> dict[str, object]:
    """Record comparable runtime metadata without copying the operator's model."""

    def command(*args: str) -> object:
        """Preserve command diagnostics even when the operator lacks privileges."""
        executable = shutil.which(args[0])
        if executable is None:
            return {"unavailable": args[0]}
        result = subprocess.run(  # noqa: S603 - fixed diagnostics with no shell
            [executable, *args[1:]],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        return {
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }

    environment: dict[str, object] = {
        "git": command("git", "rev-parse", "HEAD"),
        "git_status": command("git", "status", "--short"),
        "kernel": command("uname", "-a"),
        "l4t": Path("/etc/nv_tegra_release").read_text(),
        "jetpack": command("dpkg-query", "-W", "nvidia-jetpack"),
        "power_mode": command("nvpmodel", "-q"),
        "clocks": command("jetson_clocks", "--show"),
        "cuda": command("nvcc", "--version"),
        "gstreamer": command("gst-launch-1.0", "--version"),
        "python": sys.version,
        "mcp": version("mcp"),
        "httpx": version("httpx"),
        "sensor": os.environ["IMX_CAMERA_SENSOR"],
        "sensor_id": int(os.getenv("IMX_CAMERA_SENSOR_ID", "0")),
        "cooling": os.environ["IMX_MCP_COOLING"],
    }
    if model is None:
        return environment
    return {
        **environment,
        "tensorrt": import_module("tensorrt").__version__,
        "model_sha256": model_digest(model),
        "input_shape": model_shape(),
        "input_name": os.getenv("IMX_MCP_INPUT_NAME"),
        "precision": os.getenv("IMX_MCP_PRECISION", "fp16"),
        "trust": (
            "signed" if os.getenv("IMX_MCP_MODEL_PUBLIC_KEY") else "unsigned opt-in"
        ),
        "requested_video_encoder": os.getenv("IMX_VIDEO_ENCODER_BACKEND", "auto"),
        "preview_transport": "hls",
        "normal_rates_hz": _RATE,
        "overload_burst_size": 4,
        "overload_bursts_per_second": 15,
        "limits": {**_LIMITS, "tool_p95_ms": _TOOL_P95_MS},
    }


@pytest.mark.benchmark
def test_gpu_overload_preflight(jetson: tuple[Path, Path, Path]) -> None:
    """Check the combined overload path before committing to the full matrix."""
    model, evidence, cache = jetson
    target = evidence / "preflight"
    target.mkdir()
    seconds = 15
    write_json(
        target / "environment.json",
        {
            **describe_environment(model),
            "window_seconds": seconds,
            "release_duration_met": False,
        },
    )
    trial = Trial("gpu", jpeg=True, inference=True, preview=True, mcp=True)
    report = asyncio.run(
        run_trial(target / "gpu-overload", trial, model, cache, seconds, overload=True)
    )
    metrics = summary(report)
    issues = check_trial(metrics, trial, seconds, overload=True)
    write_json(
        target / "summary.json",
        {
            "metrics": metrics,
            "failures": issues,
            "passed": not issues,
            "release_duration_met": False,
        },
    )
    assert not issues, "\n".join(issues)


@pytest.mark.benchmark
def test_matched_mcp_performance(jetson: tuple[Path, Path, Path]) -> None:
    """Compare real CPU/GPU paths, concurrent mapper traffic, and overload."""
    model, evidence, cache = jetson
    target = evidence / "matched"
    target.mkdir()
    seconds = int(os.getenv("IMX_MCP_WINDOW_SECONDS", "30"))
    repeats = int(os.getenv("IMX_MCP_REPEATS", "3"))
    assert 10 <= seconds <= 300 and 1 <= repeats <= 5
    write_json(
        target / "environment.json",
        {
            **describe_environment(model),
            "window_seconds": seconds,
            "repeats_per_pair": repeats,
            "release_duration_met": seconds >= 30 and repeats >= 3,
        },
    )
    rows: dict[str, object] = {}

    async def measure_one(
        name: str, trial: Trial, *, overload: bool = False
    ) -> dict[str, Any]:
        """Classify one row and persist the accumulated evidence after it finishes."""
        result = await run_trial(
            target / name, trial, model, cache, seconds, overload=overload
        )
        metrics = summary(result)
        issues = check_trial(metrics, trial, seconds, overload=overload)
        rows[name] = {"metrics": metrics, "failures": issues, "passed": not issues}
        write_json(target / "summary.json", rows)
        assert not issues, f"{name}: {issues}"
        return result

    async def scenario() -> None:
        """Run sequentially because Argus capture is exclusive."""
        for name, trial in (
            ("cpu-capture", Trial("cpu")),
            ("gpu-capture", Trial("gpu")),
            ("gpu-inference", Trial("gpu", inference=True)),
            ("gpu-preview", Trial("gpu", preview=True)),
        ):
            await measure_one(name, trial)

        combined = Trial("gpu", jpeg=True, inference=True, preview=True)
        for name, trial in (
            ("cpu-jpeg-720p", Trial("cpu", jpeg=True)),
            ("cpu-jpeg-1080p", Trial("cpu", jpeg=True, height=1080)),
            ("gpu-jpeg-1080p", Trial("gpu", jpeg=True, height=1080)),
            ("gpu-inference-preview-720p", combined),
        ):
            for index in range(repeats):
                pair = f"{name}-{index + 1:02d}"
                results = {}
                for loaded in (False, True) if index % 2 == 0 else (True, False):
                    label = "loaded" if loaded else "baseline"
                    results[loaded] = await measure_one(
                        f"{pair}-{label}", replace(trial, mcp=loaded)
                    )
                deltas, issues = compare(results[False], results[True])
                rows[pair] = {
                    "deltas": deltas,
                    "failures": issues,
                    "passed": not issues,
                }
                write_json(target / "summary.json", rows)
                assert not issues, f"{pair}: {issues}"

        await measure_one("gpu-overload", replace(combined, mcp=True), overload=True)

    asyncio.run(scenario())
    assert len(rows) == 5 + 12 * repeats


def soak_growth(samples: list[dict[str, Any]]) -> tuple[float, int]:
    """Compare median RSS and peak descriptors in the first and last five minutes."""
    span = 300_000_000_000
    head = [
        sample for sample in samples if sample["at_ns"] < samples[0]["at_ns"] + span
    ]
    tail = [
        sample for sample in samples if sample["at_ns"] > samples[-1]["at_ns"] - span
    ]
    rss_growth = median(s["rss_kib"] for s in tail) - median(s["rss_kib"] for s in head)
    fd_growth = max(s["fd_count"] for s in tail) - max(s["fd_count"] for s in head)
    return rss_growth, fd_growth


@pytest.mark.benchmark
def test_mcp_inference_soak(jetson: tuple[Path, Path, Path]) -> None:
    """Watch resource growth during sustained preview and inference polling."""
    model, evidence, cache = jetson
    target = evidence / "soak"
    target.mkdir()
    seconds = int(os.getenv("IMX_MCP_SOAK_SECONDS", "3600"))
    write_json(
        target / "environment.json",
        {
            **describe_environment(model),
            "soak_seconds": seconds,
            "release_duration_met": seconds >= 3600,
        },
    )
    assert 600 <= seconds <= 7200
    trial = Trial("gpu", jpeg=True, inference=True, preview=True, mcp=True)

    report = asyncio.run(run_trial(target / "loaded", trial, model, cache, seconds))
    metrics = summary(report)
    issues = check_trial(metrics, trial, seconds)
    rss_growth, fd_growth = soak_growth(report["resources"])
    if rss_growth > _LIMITS["soak_rss_growth_kib"]:
        issues.append("rss_growth")
    if fd_growth > _LIMITS["soak_fd_growth"]:
        issues.append("fd_growth")
    result = {
        "metrics": metrics,
        "failures": issues,
        "passed": False,
        "rss_growth_kib": rss_growth,
        "fd_growth": fd_growth,
        "release_duration_met": seconds >= 3600,
        "restart_metrics": None,
    }
    write_json(target / "summary.json", result)
    assert not issues, "\n".join(issues)
    restart = summary(
        asyncio.run(run_trial(target / "restart", trial, model, cache, 10))
    )
    issues.extend(f"restart: {issue}" for issue in check_trial(restart, trial, 10))
    if restart["pid"] == metrics["pid"]:
        issues.append("restart: same_process")
    if restart["engine_sha256"] != metrics["engine_sha256"]:
        issues.append("restart: engine_changed")
    result.update(restart_metrics=restart, passed=not issues)
    write_json(target / "summary.json", result)
    assert not issues, "\n".join(issues)


def demo_command(script: Path, closed: Path, args: list[str]) -> list[str]:
    """Run the example as a script and mark a normal return from its main block."""
    return [
        sys.executable,
        "-c",
        "import runpy, sys; from pathlib import Path; "
        "marker = Path(sys.argv.pop(1)); "
        "runpy.run_path(sys.argv.pop(1), run_name='__main__'); marker.touch()",
        str(closed),
        str(script),
        *args,
    ]


def demo_arguments(model: Path, cache: Path, port: int, transport: str) -> list[str]:
    """Build the camera and model configuration shared by the browser trials."""
    key = os.getenv("IMX_MCP_MODEL_PUBLIC_KEY")
    if key is None:
        assert os.getenv("IMX_MCP_ALLOW_UNSIGNED_MODEL") == "1"
        trust = ["--allow-unsigned-model"]
    else:
        trust = ["--public-key", key]

    _, _, height, width = model_shape()
    args = [
        str(model),
        "--model-id",
        "jetson-validation",
        "--cache-dir",
        str(cache),
        "--sensor-id",
        os.getenv("IMX_CAMERA_SENSOR_ID", "0"),
        "--input-size",
        str(height),
        str(width),
        "--precision",
        os.getenv("IMX_MCP_PRECISION", "fp16"),
        "--port",
        str(port),
        "--transport",
        transport,
        "--enable-snapshot",
        *trust,
    ]
    name = os.getenv("IMX_MCP_INPUT_NAME")
    if name:
        args.extend(["--input-name", name])

    return args


def prepare_demo(target: Path, args: list[str], *, timeout: float = 1200) -> int:
    """Finish setup before starting any client deadline and retain failed attempts."""
    with (target / "prepare.log").open("x") as log:
        started = monotonic_ns()
        code = None
        try:
            result = subprocess.run(  # noqa: S603
                [sys.executable, str(_DEMO), *args, "--prepare-only"],
                cwd=_ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                timeout=timeout,
            )
            code = result.returncode
            result.check_returncode()
        finally:
            write_json(
                target / "prepare.json",
                {
                    "setup_ns": monotonic_ns() - started,
                    "exit_code": code,
                },
            )
    return started


@asynccontextmanager
async def demo_client(
    target: Path, args: list[str], started: int
) -> AsyncIterator[Client]:
    """Measure the first fresh mapped response separately from initialization."""
    command = demo_command(_DEMO, target / "closed", args)
    async with sdk_process(command, target) as client:
        initialized = monotonic_ns()
        with fail_after(20):
            while True:
                result = await client.call_tool(
                    "inference_latest", {"max_age_ms": 2000}
                )
                outcome = tool_outcome(result)
                if outcome == "ok":
                    break
                assert outcome == "no_inference_result", outcome
                await asyncio.sleep(0.25)
        received = monotonic_ns()
        assert result.structured_content is not None
        assert result.structured_content["payload"]["output_count"] > 0
        write_json(
            target / "startup.json",
            {
                "first_result_after_initialize_ns": received - initialized,
                "total_to_first_result_ns": received - started,
            },
        )
        yield client


def prepare_preview(target: Path, model: Path, cache: Path, args: list[str]) -> int:
    """Check isolated cache state and bind a warm replay to its cold engine."""
    attempt = os.getenv("IMX_MCP_STARTUP_ATTEMPT")
    environment = describe_environment(model)
    environment.update(
        preview_transport=args[args.index("--transport") + 1],
        requested_video_encoder="auto",
        attempt=attempt,
        display_kind=(
            os.getenv("IMX_MCP_DISPLAY_KIND")
            if target.name == "browser-interactive"
            else None
        ),
    )
    write_json(target / "environment.json", environment)
    if attempt is None:
        return prepare_demo(target, args)
    assert attempt in {"cold", "warm"} and target.parent.name == attempt
    assert cache == target.parent.parent / "mcp-jetson-engine-cache"
    if attempt == "cold":
        assert not cache.exists(), "cold attempt needs a new private cache"
    started = prepare_demo(target, args)
    engines = list(cache.glob("*.engine"))
    assert len(engines) == 1
    assert not engines[0].is_symlink()
    hits = re.findall(
        r"^prepared cache_hit=(True|False)$",
        (target / "prepare.log").read_text(errors="replace"),
        re.MULTILINE,
    )
    assert len(hits) == 1
    identity = {
        "engine_sha256": model_digest(engines[0]),
        "model_sha256": environment["model_sha256"],
        "precision": environment["precision"],
        "revision": environment["git"],
    }
    write_json(
        target / "cache.json", {"cache_hit": hits[0] == "True", "identity": identity}
    )
    assert (hits[0] == "True") == (attempt == "warm")
    if attempt == "warm":
        cold = target.parent.parent / "cold" / target.name / "cache.json"
        previous = json.loads(cold.read_text())
        assert not previous["cache_hit"] and previous["identity"] == identity
    return started


def verify_demo_shutdown(target: Path) -> None:
    """Require clean EOF and reopen the same physical sensor after each matrix row."""
    assert (
        target / "closed"
    ).exists(), "example did not finish its lifespan after MCP EOF"
    if not os.getenv("IMX_MCP_STARTUP_ATTEMPT"):
        return
    from imx_camera_toolkit import CameraConfig, GpuCamera

    camera = GpuCamera(
        CameraConfig(sensor_id=int(os.getenv("IMX_CAMERA_SENSOR_ID", "0")))
    )
    with camera:
        frame = camera.read(timeout=5)
        assert frame is not None
        frame.release()
    (target.parent / "reopened").touch()


def test_shared_demo_with_active_hls(
    jetson: tuple[Path, Path, Path], free_tcp_port: int
) -> None:
    """Decode production media while using real MCP tools from the example."""
    model, evidence, cache = jetson
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg, "install ffmpeg to verify actual HLS decoding"
    target = evidence / "demo"
    target.mkdir()
    args = demo_arguments(model, cache, free_tcp_port, "hls")
    started = prepare_preview(target, model, cache, args)

    async def scenario() -> None:
        """Observe media progress, freshness, and the result at the GPU JPEG gate."""
        async with demo_client(target, args, started) as client:
            assert {tool.name for tool in (await client.list_tools()).tools} == {
                "camera_status",
                "camera_capabilities",
                "camera_snapshot",
                "inference_status",
                "inference_latest",
            }
            client.read_timeout_seconds = 2
            async with httpx.AsyncClient(trust_env=False, timeout=2) as http:
                reader = HLSReader(http, f"http://127.0.0.1:{free_tcp_port}")
                health = (
                    (await http.get(reader.base + "/debug/health"))
                    .raise_for_status()
                    .json()
                )
                joined = monotonic_ns()
                await reader.open()
                try:
                    first_media = await reader.wait_media()
                    decoded, errors = await decode_frame(ffmpeg, first_media)
                    observed = monotonic_ns()
                    write_json(
                        target / "first-decode.json",
                        {
                            "encoder_backend": health["encoder_backend"],
                            "first_decode_after_join_ns": (
                                observed - joined if decoded else None
                            ),
                            "total_to_first_decode_ns": (
                                observed - started if decoded else None
                            ),
                            "decoder_errors": errors.decode(errors="replace"),
                        },
                    )
                    assert decoded, errors.decode(errors="replace")
                    if os.getenv("IMX_MCP_STARTUP_ATTEMPT"):
                        assert health["encoder_backend"] == "x264"
                    status = await client.call_tool("camera_status")
                    assert tool_outcome(status) == "ok"
                    assert status.structured_content is not None
                    assert status.structured_content["backend"] == "gpu"
                    assert status.structured_content["state"] == "ready"
                    worker = await client.call_tool("inference_status")
                    assert tool_outcome(worker) == "ok"
                    assert worker.structured_content is not None
                    assert worker.structured_content["state"] == "running"
                    mapped = await client.call_tool(
                        "inference_latest", {"max_age_ms": 2000}
                    )
                    assert tool_outcome(mapped) == "ok"
                    assert mapped.structured_content is not None
                    assert mapped.structured_content["payload"]["output_count"] > 0
                    assert 0 <= mapped.structured_content["age_ms"] <= 2000
                    assert mapped.structured_content["sequence_domain"] == "raw_capture"
                    assert (
                        mapped.structured_content["snapshot_correlation"] == "unknown"
                    )

                    stale = None
                    for _ in range(30):
                        result = await client.call_tool(
                            "inference_latest", {"max_age_ms": 1}
                        )
                        if tool_outcome(result) == "stale_inference_result":
                            stale = tool_outcome(result)
                            break
                        await asyncio.sleep(0.1)

                    snapshot = tool_outcome(await client.call_tool("camera_snapshot"))
                    next_media = await reader.wait_media()
                    frame_decoded, errors = await decode_frame(ffmpeg, next_media)
                    write_json(
                        target / "observations.json",
                        {
                            "camera": status.structured_content,
                            "inference_status": worker.structured_content,
                            "inference_latest": mapped.structured_content,
                            "strict_age_outcome": stale,
                            "gpu_snapshot_outcome": snapshot,
                            "media_bytes_before_then_after_tools": [
                                len(first_media),
                                len(next_media),
                            ],
                            "decode_frame": frame_decoded,
                            "decoder_errors": errors.decode(errors="replace"),
                            "ffmpeg": ffmpeg,
                        },
                    )
                    assert frame_decoded, errors.decode(errors="replace")
                    assert stale == "stale_inference_result"
                    assert snapshot == "snapshot_unavailable:timing_unavailable"
                finally:
                    await reader.close()

    asyncio.run(asyncio.wait_for(scenario(), timeout=300))
    verify_demo_shutdown(target)


def test_shared_demo_browser_playback(
    jetson: tuple[Path, Path, Path], free_tcp_port: int
) -> None:
    """Verify late browser playback, concurrent tools and cleanup on MCP EOF."""
    mode = os.getenv("IMX_MCP_BROWSER_MODE")
    if mode is None:
        pytest.skip("set IMX_MCP_BROWSER_MODE and start local geckodriver")
    assert mode in {"interactive", "headless"}
    model, evidence, cache = jetson
    target = evidence / f"browser-{mode}"
    target.mkdir()
    args = demo_arguments(model, cache, free_tcp_port, "webrtc")
    started = prepare_preview(target, model, cache, args)

    async def scenario() -> None:
        """Share one camera process between the MCP and browser clients."""
        async with (
            demo_client(target, args, started) as client,
            httpx.AsyncClient(trust_env=False, timeout=3) as http,
        ):
            await client.list_tools()
            await observe_playback(
                client,
                http,
                f"http://127.0.0.1:{free_tcp_port}",
                mode,
                target / "observations.jsonl",
                started,
                expected_encoder=(
                    "x264" if os.getenv("IMX_MCP_STARTUP_ATTEMPT") else None
                ),
            )

    asyncio.run(asyncio.wait_for(scenario(), timeout=300))
    verify_demo_shutdown(target)


@pytest.mark.benchmark
def test_local_camera_reconnect_soak() -> None:
    """Recreate local clients and recover capture across measured CPU sessions."""
    from statistics import median

    from tests.hardware.mcp_inference_benchmark_app import resources

    if os.getenv("IMX_MCP_RECONNECT_HARDWARE") != "1":
        pytest.skip("set IMX_MCP_RECONNECT_HARDWARE=1 on the physical Jetson")
    assert os.environ["IMX_CAMERA_SENSOR"] in {"IMX219", "IMX477"}
    assert shutil.which("tegrastats")
    seconds = int(os.getenv("IMX_MCP_SOAK_SECONDS", "3600"))
    assert 3600 <= seconds <= 7200
    target = Path(os.environ["IMX_MCP_EVIDENCE_DIR"]).resolve() / "reconnect"
    target.mkdir(parents=True)
    profile = Trial("cpu", jpeg=True)
    write_json(
        target / "environment.json",
        {
            **describe_environment(None),
            "camera": asdict(
                profile.camera_config(int(os.getenv("IMX_CAMERA_SENSOR_ID", "0")))
            ),
            "loaded_seconds": seconds,
            "status_hz": 5,
            "snapshot_hz": 1,
        },
    )
    trace: list[dict[str, Any]] = []
    first_client: dict[str, Any] | None = None
    failures: list[str] = []

    async def scenario() -> None:
        nonlocal first_client
        for label, duration in [
            ("warmup", 30),
            ("control-before", 60),
            *(
                (f"session-{cycle}", seconds // 6 + int(cycle < seconds % 6))
                for cycle in range(6)
            ),
            ("control-after", 60),
        ]:
            loaded = label.startswith("session")
            trial = replace(profile, mcp=loaded, recover_capture=loaded)
            row: dict[str, Any] = {"window": label, "seconds": duration}
            trace.append(row)
            try:
                # The CPU profile opens neither a model nor an engine cache.
                report = await asyncio.wait_for(
                    run_trial(target / label, trial, target, target, duration),
                    duration + 80,
                )
                metrics = summary(report)
                samples = report["resources"]
                size = max(1, min(300, len(samples) // 2))
                early, late = samples[:size], samples[-size:]
                rss_growth = median(s["rss_kib"] for s in late) - median(
                    s["rss_kib"] for s in early
                )
                fd_growth = max(s["fd_count"] for s in late) - max(
                    s["fd_count"] for s in early
                )
                client = resources()
                row.update(
                    metrics=metrics,
                    ready_ms=report["ready_ms"],
                    recovery_ms=report["recovery_ms"],
                    clean_shutdown=report["clean_shutdown"],
                    rss_growth_kib=rss_growth,
                    fd_growth=fd_growth,
                    client_fds=client["fd_count"],
                    client_threads=client["threads"],
                    client_rss_kib=client["rss_kib"],
                )
                issues = check_trial(metrics, trial, duration)
                if loaded:
                    if report["ready_ms"] > 15000:
                        issues.append("reconnect_deadline")
                    if (
                        rss_growth > _LIMITS["soak_rss_growth_kib"]
                        or fd_growth > _LIMITS["soak_fd_growth"]
                    ):
                        issues.append("server_resource_growth")
                    if report["start"]["camera"]["recovery_count"] != 1:
                        issues.append("expected_one_recovery")
                    if first_client is None:
                        first_client = row
                    else:
                        if (
                            row["client_threads"] > first_client["client_threads"]
                            or row["client_fds"] > first_client["client_fds"] + 2
                            or row["client_rss_kib"]
                            > first_client["client_rss_kib"]
                            + _LIMITS["soak_rss_growth_kib"]
                        ):
                            issues.append("client_resource_growth")
                failures.extend(f"{label}: {issue}" for issue in issues)
            except Exception as error:
                row["clean_shutdown"] = (target / label / "closed").exists()
                failures.append(f"{label}: {type(error).__name__}: {error}")
                raise
            finally:
                write_json(
                    target / "summary.json",
                    {
                        "windows": trace,
                        "failures": failures,
                        "completed_sessions": sum(
                            r["window"].startswith("session")
                            and "metrics" in r
                            and r.get("clean_shutdown", False)
                            for r in trace
                        ),
                    },
                )

    asyncio.run(scenario())
    assert not failures, "\n".join(failures)
