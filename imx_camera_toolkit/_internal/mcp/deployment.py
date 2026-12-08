"""ASGI factory for the dedicated single-camera systemd deployment."""

import logging
import os
from pathlib import Path

from starlette.applications import Starlette

from imx_camera_toolkit.camera import Camera, CameraConfig

from .camera_adapter import CameraReadAdapter
from .host import MCPHost
from .remote_app import create_remote_app
from .remote_auth import RemoteOAuthConfig
from .snapshot_adapter import CameraSnapshotAdapter


def create_app() -> Starlette:
    """Load systemd credentials and serve observer tools with one owned camera."""
    secret = Path(os.environ["CREDENTIALS_DIRECTORY"]) / "introspection-secret"
    config = RemoteOAuthConfig(
        resource_uri=f"https://{os.environ['MCP_AUTHORITY']}/mcp",
        issuer_uri=os.environ["MCP_ISSUER"],
        introspection_uri=os.environ["MCP_INTROSPECTION"],
        client_id=os.environ["MCP_CLIENT_ID"],
        client_secret=secret.read_text(encoding="ascii").rstrip("\n"),
        allowed_origins=(os.environ["MCP_ORIGIN"],),
    )
    logging.raiseExceptions = False
    audit = logging.getLogger("imx_camera_toolkit.mcp.audit")
    audit.handlers = [logging.StreamHandler()]
    audit.setLevel(logging.INFO)
    audit.propagate = False
    camera = Camera(CameraConfig(enable_preview=False))
    host = MCPHost(
        CameraReadAdapter(camera, backend="cpu"),
        CameraSnapshotAdapter(None),
        owned_camera=camera,
    )
    return create_remote_app(host, config)
