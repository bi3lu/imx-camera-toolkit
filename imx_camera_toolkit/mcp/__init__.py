"""Public API for embedding read-only MCP over private POSIX pipes."""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager

from imx_camera_toolkit._internal.mcp import require_sdk_version
from imx_camera_toolkit._internal.mcp.camera_adapter import CameraReadAdapter
from imx_camera_toolkit._internal.mcp.host import MCPHost
from imx_camera_toolkit._internal.mcp.inference_adapter import InferenceReadAdapter
from imx_camera_toolkit._internal.mcp.inference_serialization import (
    InferencePayloadSerializer,
    JSONValue,
)
from imx_camera_toolkit._internal.mcp.snapshot_adapter import CameraSnapshotAdapter
from imx_camera_toolkit.camera import Camera, GpuCamera
from imx_camera_toolkit.consumers import InferenceConsumer

__all__ = ["InferencePayloadSerializer", "JSONValue", "serve_local_stdio"]


async def serve_local_stdio(
    camera: Camera | GpuCamera,
    *,
    lifespan: AbstractAsyncContextManager[None] | None = None,
    enable_snapshot: bool = False,
    inference: InferenceConsumer | None = None,
    inference_serializer: InferencePayloadSerializer | None = None,
    raw_capture_sequence: bool = False,
) -> None:
    """Serve one read-only connection in its dedicated subprocess.

    The subprocess must start with private POSIX stdin and stdout pipes.
    Claiming them permanently redirects ordinary stdin to the null device
    and stdout to stderr. Start native capture and inference inside the
    application lifespan so their diagnostics cannot reach the wire.
    The host borrows resources and drains its reads before the lifespan exits.

    Args:
        camera: The application's existing primary camera binding.
        lifespan: Application startup and teardown after the pipes are claimed.
        enable_snapshot: Grant the snapshot tool for the camera's preview slot.
        inference: Grant status reads from this application-owned worker.
        inference_serializer: Also grant latest results using this projection.
        raw_capture_sequence: Declare that the worker input preserves the raw
            camera sequence for diagnostic provenance.

    Raises:
        ImportError: If the optional local MCP runtime is unavailable.
        ValueError: If the worker, mapper, or standard descriptors are invalid.
    """
    try:
        require_sdk_version()

        from imx_camera_toolkit._internal.mcp.sdk_server import (
            DEFAULT_TOOLS,
            INFERENCE_LATEST_TOOL,
            INFERENCE_SCOPE,
            INFERENCE_STATUS_TOOL,
            OBSERVER_SCOPE,
            SNAPSHOT_SCOPE,
            SNAPSHOT_TOOL,
        )
        from imx_camera_toolkit._internal.mcp.stdio import serve_camera_stdio

    except ImportError as error:
        raise ImportError(
            'Local stdio requires the optional "imx-camera-toolkit[mcp]" runtime.'
        ) from error

    tools = set(DEFAULT_TOOLS)
    grants = {OBSERVER_SCOPE}

    if enable_snapshot:
        tools.add(SNAPSHOT_TOOL)
        grants.add(SNAPSHOT_SCOPE)

    adapter = None

    if inference is not None:
        adapter = InferenceReadAdapter.from_worker(
            inference, raw_capture_sequence=raw_capture_sequence
        )
        tools.add(INFERENCE_STATUS_TOOL)
        grants.add(INFERENCE_SCOPE)

    if inference_serializer is not None:
        tools.add(INFERENCE_LATEST_TOOL)

    host = MCPHost(
        CameraReadAdapter(camera),
        CameraSnapshotAdapter(camera if enable_snapshot else None),
        inference_adapter=adapter,
        inference_serializer=inference_serializer,
    )
    await serve_camera_stdio(
        host, enabled_tools=tools, grants=grants, lifespan=lifespan
    )
