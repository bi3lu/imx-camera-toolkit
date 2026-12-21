"""Measure the shipped WebRTC page through a local Firefox WebDriver."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic_ns, time_ns
from typing import TYPE_CHECKING, Any

import httpx
from anyio import fail_after

if TYPE_CHECKING:
    from mcp import Client

_SAMPLE = """
const video = document.getElementById("preview");
const codecs = window.RTCRtpReceiver?.getCapabilities?.("video")?.codecs;
return {
    status: document.getElementById("status")?.textContent,
    h264: codecs ? codecs.some(c => c.mimeType.toLowerCase() === "video/h264") : null,
    rtc: JSON.parse(video?.dataset.webrtc ?? "null"),
    width: video?.videoWidth, height: video?.videoHeight, time: video?.currentTime,
    ready: video?.readyState, paused: video?.paused,
    error: video?.error?.code, elementFrames: video?.getVideoPlaybackQuality?.().totalVideoFrames
};
"""


@asynccontextmanager
async def firefox(
    driver: httpx.AsyncClient, mode: str
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Create a fresh Firefox profile and close it even on a failed observation."""
    options = {"args": ["-headless"] if mode == "headless" else []}
    capabilities = {"browserName": "firefox", "moz:firefoxOptions": options}
    response = await driver.post(
        "/session", json={"capabilities": {"alwaysMatch": capabilities}}
    )
    session = response.raise_for_status().json()["value"]
    path = f"/session/{session['sessionId']}"
    try:
        yield path, session["capabilities"]
    finally:
        (await driver.delete(path)).raise_for_status()


def decoded_frames(sample: dict[str, Any]) -> int:
    """Return a positive RTC decode count only for an identified session."""
    rtc = sample.get("rtc")
    if not isinstance(rtc, dict) or rtc.get("generation") is None:
        return 0
    count = rtc.get("framesDecoded")
    return count if isinstance(count, int) and count > 0 else 0


def playback_advanced(first: dict[str, Any], later: dict[str, Any]) -> bool:
    """Require RTC and clock progress even when Firefox reports zero element frames."""
    return bool(
        0 < decoded_frames(first) < decoded_frames(later)
        and first["rtc"]["generation"] == later["rtc"]["generation"]
        and min(first["width"], first["height"], later["width"], later["height"]) > 0
        and later["time"] > first["time"]
        and not first["paused"]
        and not later["paused"]
    )


async def observe_playback(
    client: Client,
    http: httpx.AsyncClient,
    url: str,
    mode: str,
    output: Path,
    started: int,
    expected_encoder: str | None = None,
) -> None:
    """Join after encode starts and bracket real camera and inference calls."""
    with fail_after(45):
        while True:
            health = (await http.get(url + "/debug/health")).raise_for_status().json()

            if health["encoded_frames"] > 1:
                break

            await asyncio.sleep(0.25)

    async with (
        httpx.AsyncClient(
            base_url="http://127.0.0.1:4444", trust_env=False, timeout=30
        ) as driver,
        firefox(driver, mode) as (session, caps),
    ):
        with output.open("x", encoding="utf-8", buffering=1) as log:

            def record(**fields: object) -> None:
                """Flush each observation so a timeout preserves the failing stage."""
                print(json.dumps({"unix_ns": time_ns(), **fields}), file=log)

            record(
                browser=caps["browserName"],
                version=caps["browserVersion"],
                mode=mode,
                transport="webrtc",
                encoded_before_join=health["encoded_frames"],
                encoder_backend=health["encoder_backend"],
                driver_version=caps.get("moz:geckodriverVersion"),
            )
            if expected_encoder:
                assert health["encoder_backend"] == expected_encoder
            assert caps["moz:headless"] == (mode == "headless")
            joined = monotonic_ns()
            (await driver.post(session + "/url", json={"url": url})).raise_for_status()
            first = None
            decoded = False

            with fail_after(45):
                while True:
                    response = await driver.post(
                        session + "/execute/sync", json={"script": _SAMPLE, "args": []}
                    )
                    sample = response.raise_for_status().json()["value"]
                    observed = monotonic_ns()
                    record(browser_sample=sample)
                    if not decoded and decoded_frames(sample):
                        decoded = True
                        record(
                            first_decode_after_join_ns=observed - joined,
                            total_to_first_decode_ns=observed - started,
                        )
                    health = (
                        (await http.get(url + "/debug/health"))
                        .raise_for_status()
                        .json()
                    )
                    record(
                        sender=[
                            {
                                key: peer[key]
                                for key in (
                                    "signaling_state",
                                    "ice_connection_state",
                                    "connection_state",
                                    "frames_pushed",
                                    "rtp_packets_sent",
                                    "rtp_bytes_sent",
                                )
                            }
                            for peer in health["clients"]
                        ],
                    )

                    if first and playback_advanced(first, sample):
                        break

                    camera = await client.call_tool("camera_status")
                    latest = await client.call_tool(
                        "inference_latest", {"max_age_ms": 2000}
                    )
                    camera_body = camera.structured_content or {}
                    result = latest.structured_content or {}
                    record(
                        camera=camera_body.get("state"),
                        inference=result.get("status"),
                        sequence=result.get("frame_sequence"),
                        age_ms=result.get("age_ms"),
                    )

                    if (
                        not camera.is_error
                        and not latest.is_error
                        and camera_body.get("state") == "ready"
                        and result.get("status") == "ready"
                        and 0 <= result["age_ms"] <= 2000
                    ):
                        if not decoded_frames(sample) or sample["paused"]:
                            first = None
                        elif (
                            first is None
                            or first["rtc"]["generation"] != sample["rtc"]["generation"]
                            or min(first["width"], first["height"]) <= 0
                        ):
                            first = sample
                    else:
                        first = None

                    await asyncio.sleep(0.5)
            leaving = monotonic_ns()
            with fail_after(5):
                (
                    await driver.post(session + "/url", json={"url": "about:blank"})
                ).raise_for_status()
                while True:
                    health = (
                        (await http.get(url + "/debug/health"))
                        .raise_for_status()
                        .json()
                    )

                    if health["active_clients"] == 0:
                        record(
                            disconnected=True, peer_removal_ns=monotonic_ns() - leaving
                        )
                        break

                    await asyncio.sleep(0.1)
