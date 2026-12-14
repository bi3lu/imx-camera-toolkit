"""Exercise rolling HLS responses over a real HTTP connection."""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path

import httpx
import pytest
import uvicorn
from starlette.types import Message, Receive, Scope, Send

from imx_camera_toolkit import GpuCamera, HardwareVideoConfig
from imx_camera_toolkit.production_preview import (
    PreviewTransport,
    ProductionPreviewConfig,
    ProductionPreviewServer,
    create_production_preview_app,
)


@pytest.mark.integration
def test_rolling_assets_survive_changes_after_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rewrite playlists and evict segments exactly when headers are sent."""
    server = ProductionPreviewServer(
        GpuCamera(video_config=HardwareVideoConfig()),
        ProductionPreviewConfig(transport=PreviewTransport.HLS, hls_directory=tmp_path),
    )
    server._running = True
    client_id = server.create_hls_session()
    app = create_production_preview_app(server, manage_server=False)
    base = f"/api/preview/hls/{client_id}/"
    playlist = tmp_path / "playlist.m3u8"
    short = b"#EXTM3U\nsegment00001.ts\n"
    long = short + b"segment00002.ts\n"
    segment = tmp_path / "segment00001.ts"
    payload = b"G" * (1024 * 1024 + 188)

    evicted = tmp_path / "segment00002.ts"
    resolve = server.hls_asset

    def resolve_and_evict(client_id: str, asset: str) -> Path:
        path = resolve(client_id, asset)
        if path == evicted:
            path.unlink()
        return path

    monkeypatch.setattr(server, "hls_asset", resolve_and_evict)

    async def rolling(scope: Scope, receive: Receive, send: Send) -> None:
        async def send_and_roll(message: Message) -> None:
            await send(message)
            if message["type"] == "http.response.start" and message["status"] in (
                200,
                206,
            ):
                if scope["path"] == base + playlist.name:
                    playlist.write_bytes(
                        long if playlist.read_bytes() == short else short
                    )
                elif scope["path"] == base + segment.name:
                    segment.unlink()

        await app(scope, receive, send_and_roll)

    async def check() -> None:
        playlist.write_bytes(short)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            http = uvicorn.Server(
                uvicorn.Config(rolling, lifespan="off", log_level="error")
            )
            serving = asyncio.create_task(http.serve(sockets=[listener]))
            try:
                async with httpx.AsyncClient(
                    base_url=f"http://127.0.0.1:{port}", trust_env=False
                ) as client:
                    for expected in (short, long, short, long):
                        result = await client.get(base + playlist.name)
                        assert result.status_code == 200
                        assert result.content == expected
                        assert int(result.headers["content-length"]) == len(expected)
                        assert (
                            result.headers["content-type"]
                            == "application/vnd.apple.mpegurl"
                        )
                        assert "no-store" in result.headers["cache-control"]
                    evicted.write_bytes(payload)
                    missing = await client.get(base + evicted.name)
                    assert missing.status_code == 404
                    assert missing.json() == {"detail": "HLS asset unavailable"}
                    for headers in ({}, {"Range": "bytes=17-187"}):
                        segment.write_bytes(payload)
                        result = await client.get(base + segment.name, headers=headers)
                        assert result.status_code == (206 if headers else 200)
                        assert result.content == (
                            payload[17:188] if headers else payload
                        )
                        assert int(result.headers["content-length"]) == len(
                            result.content
                        )
                        assert result.headers["content-type"] == "video/mp2t"
                        assert (
                            await client.get(base + segment.name)
                        ).status_code == 404
            finally:
                http.should_exit = True
                await asyncio.wait_for(serving, timeout=5)

    asyncio.run(check())
