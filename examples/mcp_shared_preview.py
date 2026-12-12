"""Serve local MCP snapshots and loopback MJPEG from one Jetson CPU camera."""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from mcp import Client, StdioServerParameters
from mcp_types import ImageContent

from examples.mcp_inference_app import _http_preview
from examples.mcp_local_observer import _metadata
from imx_camera_toolkit import Camera, CameraConfig
from imx_camera_toolkit.api import create_app
from imx_camera_toolkit.mcp import serve_local_stdio


async def serve() -> None:
    """Borrow one application-owned camera until the local client disconnects."""
    camera = Camera(CameraConfig(sensor_id=0, sensor_mode=2, enable_preview=True))

    @asynccontextmanager
    async def lifespan() -> AsyncIterator[None]:
        """Bind loopback before opening capture and stop HTTP before the camera."""
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 8000))

            with camera:
                app = create_app(camera, manage_camera=False)

                async with _http_preview(app, listener):
                    yield

    await serve_local_stdio(camera, lifespan=lifespan(), enable_snapshot=True)


async def observe() -> None:
    """Keep preview active while the operator requests status and one timed JPEG."""
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "examples.mcp_shared_preview", "--serve"]
    )
    async with Client(server) as client:
        await client.list_tools()
        await asyncio.to_thread(
            input, "Open http://127.0.0.1:8000/ and press Enter with preview playing: "
        )
        status = _metadata("camera_status", await client.call_tool("camera_status"))
        print("camera_status", json.dumps(status, indent=2))
        snapshot = await client.call_tool(
            "camera_snapshot", {"max_age_ms": 2000, "wait_ms": 500}
        )
        metadata = _metadata("camera_snapshot", snapshot)
        if not any(
            isinstance(block, ImageContent) and block.mime_type == "image/jpeg"
            for block in snapshot.content
        ):
            raise RuntimeError("The snapshot response is missing its JPEG.")
        print("camera_snapshot", json.dumps(metadata, indent=2))
        await asyncio.to_thread(
            input, "Press Enter to close preview and release sensor 0: "
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", help="serve private MCP pipes")
    asyncio.run(serve() if parser.parse_args().serve else observe())
