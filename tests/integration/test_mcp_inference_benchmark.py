"""Exercise the Jetson benchmark orchestration without hardware dependencies."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from imx_camera_toolkit.camera import (
    CameraStats,
    EncodedStreamDescription,
    GpuCamera,
    GpuFrame,
    VideoCodec,
    VideoEncodeStats,
)
from imx_camera_toolkit.inference import FrameSpec, InferenceResult, TensorOutput
from imx_camera_toolkit.production_preview import ProductionPreviewServer
from imx_camera_toolkit.testing import mock_gpu_frame
from tests.hardware import mcp_inference_benchmark_app as app
from tests.hardware import test_mcp_inference_jetson as benchmark


@pytest.mark.integration
def test_demo_launcher_forwards_arguments_and_marks_clean_eof(tmp_path: Path) -> None:
    """Exercise the hardware launcher in a child that reports its actual argv."""
    script = tmp_path / "demo script.py"
    script.write_text(
        "import json, sys\n"
        "assert __name__ == '__main__'\n"
        "assert sys.stdin.read() == ''\n"
        "print(json.dumps(sys.argv))\n"
        "if '--fail' in sys.argv: sys.exit(2)\n"
    )
    closed = tmp_path / "closed"
    args = [str(tmp_path / "my model.onnx"), "--public-key", "my key", "--port", "8000"]
    command = benchmark.demo_command(script, closed, args)
    failed = subprocess.run([*command, "--fail"], input=b"", timeout=5)  # noqa: S603
    assert failed.returncode == 2
    assert not closed.exists()
    result = subprocess.run(  # noqa: S603
        command, input=b"", capture_output=True, check=True, timeout=5
    )
    assert json.loads(result.stdout) == [str(script), *args]
    assert closed.is_file()


def _synthetic_process(directory: Path, model: Path, cache: Path) -> None:
    """Run real benchmark lifecycles, telemetry and stdio with synthetic NVMM."""

    class Camera(GpuCamera):
        """Publish bounded metadata-only frames through the real worker hub."""

        sequence = 0

        def start(self) -> None:
            """Start publishing fake frames on the process's async loop."""
            self._running.set()
            self._recovery.set_state("running")
            self.task = asyncio.create_task(self.publish_frames())

        async def publish_frames(self) -> None:
            """Exercise the latest-frame slot and lease release across threads."""
            while True:
                self.sequence += 1
                frame = mock_gpu_frame(
                    object(),
                    width=1280,
                    height=720,
                    sequence=self.sequence,
                    timestamp_ns=monotonic_ns(),
                )
                self._gpu_publisher.publish(frame)
                self._frame_hub.publish(frame)
                await asyncio.sleep(0.02)

        def stats(self) -> CameraStats:
            """Report increasing counters without requiring an Argus backend."""
            return replace(super().stats(), captured_frames=self.sequence)

        @property
        def video_stats(self) -> VideoEncodeStats:
            """Report video access units independently of HLS segments."""
            return VideoEncodeStats(encoded_frames=self.sequence)

        @property
        def encoded_stream_description(self) -> EncodedStreamDescription:
            """Include binary codec metadata that must stay out of the JSON."""
            return EncodedStreamDescription(
                codec=VideoCodec.H264, sps=bytes.fromhex("6742001f")
            )

        @property
        def video_encoder_backend(self) -> str:
            """Return a consistent resolved encoder across the synthetic pair."""
            return "x264"

        def stop(self) -> None:
            """Close the synthetic publisher when the real lifespan ends."""
            self.task.cancel()
            super().stop()

    class Runner:
        """Return a descriptor from the prepared frame without touching pixels."""

        cache_hit = True
        engine_cache_path = Path(__file__)

        def prepare(self, spec: FrameSpec) -> None:
            """Confirm every synthetic frame follows the prepared layout."""
            self.spec = spec

        def infer(self, frame: GpuFrame) -> InferenceResult:
            """Return deterministic timings and metadata through the real mapper."""
            assert self.spec == FrameSpec.from_gpu_frame(frame)
            return InferenceResult(
                frame.sequence,
                frame.timestamp_ns,
                500_000,
                (TensorOutput("scores", (1, 3), "float32", object()),),
            )

        def close(self) -> None:
            """There are no native allocations to release."""

    class Preview(ProductionPreviewServer):
        """Serve loopback HLS assets without loading the native packager."""

        def start(self) -> None:
            """Schedule rolling assets while retaining real session accounting."""
            self._running = True
            self.task = asyncio.create_task(self.publish_segments())

        async def publish_segments(self) -> None:
            """Publish bounded synthetic MPEG-TS responses in playlist order."""
            path = self.config.hls_directory
            assert path is not None
            for number in range(200):
                name = f"segment{number:05}.ts"
                (path / name).write_bytes(b"G" * 188)
                temporary = path / "playlist.tmp"
                temporary.write_text(f"#EXTM3U\n#EXTINF:0.1,\n{name}\n")
                temporary.replace(path / "playlist.m3u8")
                await asyncio.sleep(0.2)

        def stop(self) -> None:
            """Stop synthetic updates before removing the HLS directory."""
            self.task.cancel()
            super().stop()

    profile = app.Trial(**json.loads((directory / "trial.json").read_text()))
    sampler = SimpleNamespace(start=lambda: None, stop=lambda: 42.0, sample_count=2)
    resources = {
        "rss_kib": 2048,
        "fd_count": 6,
        "thermal": {"thermal_zone0": {"type": "synthetic", "millidegrees_c": 40_000}},
    }
    with (
        patch.object(app, "GpuCamera", Camera),
        patch.object(app, "ProductionPreviewServer", Preview),
        patch.object(app, "make_runner", return_value=Runner()),
        patch.object(app, "TegrastatsSampler", return_value=sampler),
        patch.object(app, "resources", return_value=resources),
    ):
        asyncio.run(app.run(directory, profile, model, cache))


@pytest.mark.integration
@pytest.mark.skipif(os.name != "posix", reason="POSIX pipes")
def test_benchmark_records_matched_windows_and_live_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check both child modes, retained counters, tool traffic and clean EOF."""
    pytest.importorskip("mcp")
    pytest.importorskip("uvicorn")
    pytest.importorskip("fastapi")
    command = [
        sys.executable,
        "-c",
        "import runpy, sys; from pathlib import Path; "
        "runpy.run_path(sys.argv[1])['_synthetic_process'](*map(Path, sys.argv[2:]))",
        str(Path(__file__).resolve()),
    ]
    monkeypatch.setattr(benchmark, "_APP_COMMAND", command)
    monkeypatch.setenv("IMX_MCP_ALLOW_UNSIGNED_MODEL", "1")
    monkeypatch.delenv("IMX_MCP_MODEL_PUBLIC_KEY", raising=False)
    monkeypatch.setattr(benchmark, "prepare_demo", lambda *_: monotonic_ns())

    async def scenario() -> None:
        """Compare isolated synthetic runs through the real trial controller."""
        trial = app.Trial("gpu", jpeg=True, inference=True, preview=True)
        initial = await benchmark.run_trial(
            tmp_path / "baseline", trial, tmp_path, tmp_path, 2
        )
        loaded_trial = replace(trial, mcp=True)
        loaded = await benchmark.run_trial(
            tmp_path / "loaded", loaded_trial, tmp_path, tmp_path, 2
        )
        metrics = benchmark.summary(loaded)
        assert loaded["clean_shutdown"] and initial["clean_shutdown"]
        assert 1.9 <= metrics["elapsed_seconds"] <= 2.5
        assert metrics["capture_fps"] > 20
        assert metrics["gpu_percent"] == 42.0
        assert loaded["stop"]["preview"]["stream"]["profile_level_id"] == "42001f"
        assert metrics["preview_delivery"]["segments"] > 0
        assert metrics["preview_delivery"]["decoded"] == {"first": True, "last": True}
        journal = tmp_path / "loaded" / "resources.jsonl"
        assert [
            json.loads(line) for line in journal.read_text().splitlines()
        ] == loaded["resources"]
        assert metrics["inference_mean_ms"] == 0.5 and metrics["inference_p95_ms"] == 1
        assert metrics["off_worker_calls"] == metrics["duplicate_sequences"] == 0
        assert metrics["tools"]["inference_latest"]["outcomes"].keys() == {"ok"}
        assert metrics["tools"]["camera_snapshot"]["outcomes"].keys() == {
            "snapshot_unavailable:timing_unavailable"
        }
        deltas, issues = benchmark.compare(initial, loaded)
        assert deltas["rss_peak_delta_kib"] == 0
        assert "warm_cache_in_both_trials" not in issues
        assert metrics["engine_sha256"] == app.model_digest(Path(__file__))
        assert metrics["preview_delivery"]["media_polls"] >= 2
        assert metrics["preview_delivery"]["playlist_bytes"] > 0
        assert metrics["tools"]["inference_latest"]["calls_per_second"] > 0
        _, issues = benchmark.compare(initial, {**loaded, "engine_sha256": "changed"})
        assert "same_engine" in issues

        lower_fps = {**loaded, "stop": {**loaded["stop"]}}
        lower_fps["stop"]["camera"] = {
            **loaded["stop"]["camera"],
            "captured_frames": loaded["start"]["camera"]["captured_frames"] + 5,
        }
        _, issues = benchmark.compare(initial, lower_fps)
        assert "capture_fps" in issues

        overload = await benchmark.run_trial(
            tmp_path / "overload", loaded_trial, tmp_path, tmp_path, 2, overload=True
        )
        calls = benchmark.summary(overload)["tools"]["inference_latest"]["outcomes"]
        assert calls["ok"] > 0
        assert calls["rate_limited"] > 0
        assert overload["post_overload_status"] == "ok"

        overload_metrics = benchmark.summary(overload)
        overload_metrics["tools"]["inference_latest"]["calls_per_second"] = 44.9
        overload_metrics["preview_delivery"].update(media_polls=1, segments=7)
        overload_metrics.update(
            cache_hit=False, elapsed_seconds=14, resource_span_seconds=12
        )
        issues = benchmark.check_trial(
            overload_metrics, loaded_trial, 15, overload=True
        )
        assert {
            "overload_offered_load",
            "active_hls",
            "hls_decode",
            "warm_cache",
            "window_duration",
            "resource_span",
        } <= set(issues)
        overload_metrics["preview_delivery"]["media_polls"] = 2
        overload_metrics["preview_delivery"]["decoded"]["last"] = False
        overload_metrics["post_overload_status"] = "rate_limited"
        issues = benchmark.check_trial(overload_metrics, loaded_trial, 2, overload=True)
        assert {"post_overload_status", "hls_decode"} <= set(issues)

    with (
        patch(
            "tests.hardware.test_mcp_inference_jetson.shutil.which",
            return_value="ffmpeg",
        ),
        patch.object(benchmark, "decode_frame", return_value=(True, b"")) as decoder,
    ):
        asyncio.run(asyncio.wait_for(scenario(), timeout=40))
        assert decoder.await_count == 6


@pytest.mark.integration
def test_soak_growth_uses_elapsed_time_and_even_sample_medians() -> None:
    """Exclude middle spikes and average both central values for even windows."""
    samples = [
        {"at_ns": second * 10**9, "rss_kib": rss, "fd_count": descriptors}
        for second, rss, descriptors in (
            (0, 100, 4),
            (299, 110, 6),
            (300, 999, 99),
            (3300, 999, 99),
            (3301, 120, 8),
            (3600, 150, 5),
        )
    ]
    assert benchmark.soak_growth(samples) == (30, 2)


@pytest.mark.integration
def test_browser_playback_requires_rtc_and_clock_progress() -> None:
    """Reject packet-only, cross-session and stalled video observations."""
    from tests.hardware.browser_playback import playback_advanced

    rtc = {"generation": 1, "framesDecoded": 8, "packetsReceived": 100}
    first = {
        "elementFrames": 0,
        "rtc": rtc,
        "width": 1280,
        "height": 720,
        "time": 1.0,
        "paused": False,
    }
    later = first | {"rtc": rtc | {"framesDecoded": 12}, "time": 1.5}
    assert playback_advanced(first, later)
    missing_metrics: list[dict[str, object]] = [
        {},
        {"rtc": {}},
        {"rtc": {"generation": 1}},
        {"rtc": {"framesDecoded": 12}},
    ]
    for absent in missing_metrics:
        assert not playback_advanced(absent, later)
        assert not playback_advanced(first, absent)
    for stalled in (
        later | {"rtc": rtc, "elementFrames": 10},
        later | {"rtc": None},
        later | {"rtc": rtc | {"packetsReceived": 200}},
        later | {"rtc": rtc | {"framesDecoded": None}},
        later | {"rtc": {"generation": 2, "framesDecoded": 50}},
        later | {"width": 0},
        later | {"time": 1.0},
        later | {"paused": True},
    ):
        assert not playback_advanced(first, stalled)


@pytest.mark.integration
def test_setup_precedes_client_and_keeps_failed_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bound a blocked setup independently and preserve each child outcome."""
    script = tmp_path / "demo.py"
    script.write_text(
        "import sys, threading\n"
        "assert sys.argv.count('my model.onnx') == 1\n"
        "assert sys.argv.count('--prepare-only') == 1\n"
        "if '--blocked' in sys.argv: threading.Event().wait(30)\n"
        "if '--invalid' in sys.argv: sys.exit(7)\n"
        "print('prepared', file=sys.stderr)\n"
    )
    monkeypatch.setattr(benchmark, "_DEMO", script)
    args = ["my model.onnx"]
    for mode in ("blocked", "invalid", "ready"):
        target = tmp_path / mode
        target.mkdir()
        if mode == "blocked":
            with pytest.raises(subprocess.TimeoutExpired):
                benchmark.prepare_demo(target, [*args, "--blocked"], timeout=0.5)
        elif mode == "invalid":
            with pytest.raises(subprocess.CalledProcessError):
                benchmark.prepare_demo(target, [*args, "--invalid"], timeout=5)
        else:
            assert benchmark.prepare_demo(target, args, timeout=5) <= monotonic_ns()
            assert (target / "prepare.log").read_text().strip() == "prepared"
        report = json.loads((target / "prepare.json").read_text())
        assert report["setup_ns"] > 0
        assert report["exit_code"] == {"blocked": None, "invalid": 7, "ready": 0}[mode]
        assert not (target / "closed").exists()


@pytest.mark.integration
@pytest.mark.parametrize("replay", ["hit", "rebuild", "changed"])
def test_preview_cache_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replay: str
) -> None:
    """Reject rebuilt engines and mismatched warm identities even on setup success."""
    cache = tmp_path / "mcp-jetson-engine-cache"
    engine = cache / "test.engine"
    model = tmp_path / "test.onnx"
    args = [str(model), "--transport", "webrtc"]
    monkeypatch.setattr(
        benchmark,
        "describe_environment",
        lambda _: {
            "model_sha256": "fixture",
            "git": {"stdout": "revision"},
            "precision": "fp16",
        },
    )

    def prepare(target: Path, args: list[str]) -> int:
        """Simulate a validated setup or a silent rebuild."""
        hit = engine.exists() and replay != "rebuild"
        cache.mkdir(exist_ok=True)
        engine.write_bytes(b"changed" if hit and replay == "changed" else b"initial")
        (target / "prepare.log").write_text(f"prepared cache_hit={hit}\n")
        return monotonic_ns()

    monkeypatch.setattr(benchmark, "prepare_demo", prepare)
    for attempt in ("cold", "warm"):
        monkeypatch.setenv("IMX_MCP_STARTUP_ATTEMPT", attempt)
        target = tmp_path / attempt / "browser-headless"
        target.mkdir(parents=True)
        if attempt == "warm" and replay != "hit":
            with pytest.raises(AssertionError):
                benchmark.prepare_preview(target, model, cache, args)
        else:
            benchmark.prepare_preview(target, model, cache, args)
        assert (
            json.loads((target / "environment.json").read_text())["preview_transport"]
            == "webrtc"
        )
        assert json.loads((target / "cache.json").read_text())["cache_hit"] == (
            attempt == "warm" and replay != "rebuild"
        )


@pytest.mark.integration
def test_preview_matrix_retains_failed_cold_attempt(tmp_path: Path) -> None:
    """Exercise six independent pytest launches without a camera or a driver."""
    python = tmp_path / "python"
    python.write_text(
        "#!/bin/sh\n"
        'if [ "$IMX_MCP_BROWSER_MODE/$IMX_MCP_STARTUP_ATTEMPT" = hls/cold ]; then exit 7; fi\n'
        'touch "$IMX_MCP_EVIDENCE_DIR/reopened"\n'
    )
    python.chmod(0o700)
    result = subprocess.run(  # noqa: S603
        ["/bin/bash", "tests/hardware/preview_startup.sh"],
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "IMX_MCP_INFERENCE_HARDWARE": "1",
            "IMX_MCP_DISPLAY_KIND": "xvfb",
            "IMX_MCP_EVIDENCE_DIR": str(tmp_path),
        },
        check=False,
        timeout=10,
    )
    assert result.returncode == 1
    (root,) = tmp_path.glob("startup.*")
    for mode in ("hls", "interactive", "headless"):
        for attempt in ("cold", "warm"):
            directory = root / mode / attempt
            expected = 7 if (mode, attempt) == ("hls", "cold") else 0
            assert int((directory / "test.exit").read_text()) == expected
            test = "with_active_hls" if mode == "hls" else "browser_playback"
            assert f"test_shared_demo_{test}" in (directory / "command.txt").read_text()


@pytest.mark.integration
@pytest.mark.parametrize("declared", ["187", "189"])
def test_hls_rejects_mismatched_asset_lengths(declared: str) -> None:
    """Reject truncated and overlong assets even when the transport accepts them."""
    response = httpx.Response(
        200,
        request=httpx.Request("GET", "http://127.0.0.1/segment00001.ts"),
        headers={"Content-Length": declared},
        content=b"G" * 188,
    )
    with pytest.raises(AssertionError, match="HLS length mismatch"):
        benchmark.HLSReader.checked_body(response)


@pytest.mark.integration
def test_aborted_trial_retains_last_complete_resource_sample(tmp_path: Path) -> None:
    """Preserve the journal and report progress without copying private errors."""
    target = tmp_path / "loaded"
    journal = target / "resources.jsonl"
    content = '{"at_ns": 10, "rss_kib": 100}\n{"at_ns":'

    async def abort(*args: object, **kwargs: object) -> None:
        """Simulate a child stopping during its second resource write."""
        journal.write_text(content)
        raise TimeoutError("private path")

    with patch.object(benchmark, "_measure_trial", abort), pytest.raises(TimeoutError):
        asyncio.run(
            benchmark.run_trial(target, app.Trial("gpu"), tmp_path, tmp_path, 15)
        )
    record = json.loads((target / "abort.json").read_text())
    assert record["last_sample"] == {"at_ns": 10, "rss_kib": 100}
    assert record["elapsed_seconds"] >= 0 and record["error_type"] == "TimeoutError"
    assert "private path" not in str(record)
    assert journal.read_text() == content


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["", "arm", "pair"])
def test_matrix_records_each_decision_before_advancing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Exercise all 41 release rows and stop immediately on a failed arm or pair."""
    monkeypatch.setenv("IMX_MCP_WINDOW_SECONDS", "30")
    monkeypatch.setenv("IMX_MCP_REPEATS", "3")
    with (
        patch.object(benchmark, "describe_environment", return_value={}),
        patch.object(benchmark, "run_trial", return_value={}) as run,
        patch.object(benchmark, "summary", return_value={}),
        patch.object(
            benchmark,
            "check_trial",
            return_value=["capture_fps"] if failure == "arm" else [],
        ),
        patch.object(
            benchmark,
            "compare",
            return_value=({}, ["rss_delta"] if failure == "pair" else []),
        ),
    ):
        fixture = (tmp_path, tmp_path, tmp_path)
        if failure:
            with pytest.raises(AssertionError, match="capture_fps|rss_delta"):
                benchmark.test_matched_mcp_performance(fixture)
        else:
            benchmark.test_matched_mcp_performance(fixture)
    rows = json.loads((tmp_path / "matched/summary.json").read_text())
    names = [call.args[0].name for call in run.await_args_list]
    if failure:
        assert len(names) == (1 if failure == "arm" else 6)
        assert sum(not row["passed"] for row in rows.values()) == 1
        assert "gpu-overload" not in rows
        return
    assert len(rows) == 41 and all(row["passed"] for row in rows.values())
    assert sum("deltas" in row for row in rows.values()) == 12
    assert names[:4] == ["cpu-capture", "gpu-capture", "gpu-inference", "gpu-preview"]
    assert names[-1] == "gpu-overload" and run.await_args_list[-1].kwargs["overload"]
    for index in range(4, 28, 6):
        assert [name.split("-")[-1] for name in names[index : index + 6]] == [
            "baseline",
            "loaded",
            "loaded",
            "baseline",
            "baseline",
            "loaded",
        ]


@pytest.mark.integration
@pytest.mark.parametrize("retry", ["fresh", "same_process", "engine_changed", "abort"])
def test_soak_requires_fresh_restart_with_same_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retry: str
) -> None:
    """Keep the one-hour result pending until the independent restart passes."""
    monkeypatch.setenv("IMX_MCP_SOAK_SECONDS", "3600")
    samples = [
        {"at_ns": t, "rss_kib": 100, "fd_count": 5} for t in (0, 3600_000_000_000)
    ]
    first = {"pid": 1, "engine_sha256": "original"}
    second = {
        "pid": 1 if retry == "same_process" else 2,
        "engine_sha256": "different" if retry == "engine_changed" else "original",
    }
    with (
        patch.object(benchmark, "describe_environment", return_value={}),
        patch.object(
            benchmark,
            "run_trial",
            side_effect=[
                {"resources": samples},
                TimeoutError() if retry == "abort" else {},
            ],
        ) as run,
        patch.object(benchmark, "summary", side_effect=[first, second]),
        patch.object(benchmark, "check_trial", return_value=[]),
    ):
        fixture = (tmp_path, tmp_path, tmp_path)
        if retry == "fresh":
            benchmark.test_mcp_inference_soak(fixture)
        else:
            with pytest.raises(TimeoutError if retry == "abort" else AssertionError):
                benchmark.test_mcp_inference_soak(fixture)
    assert [call.args[4] for call in run.await_args_list] == [3600, 10]
    result = json.loads((tmp_path / "soak/summary.json").read_text())
    assert result["metrics"] == first and result["release_duration_met"]
    assert result["passed"] == (retry == "fresh")
    if retry == "abort":
        assert result["restart_metrics"] is None
    elif retry != "fresh":
        assert result["failures"] == [f"restart: {retry}"]
