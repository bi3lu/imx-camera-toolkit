"""Verify remote MCP authorization with a synthetic OAuth issuer and camera."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING
from urllib.parse import parse_qs

import pytest

from imx_camera_toolkit import CameraStats
from imx_camera_toolkit._internal.mcp.camera_adapter import CameraReadAdapter
from imx_camera_toolkit._internal.mcp.host import MCPHost
from imx_camera_toolkit._internal.mcp.snapshot_adapter import CameraSnapshotAdapter

pytest.importorskip("mcp")
if TYPE_CHECKING:
    import httpx2
else:
    httpx2 = pytest.importorskip("httpx2")

from imx_camera_toolkit._internal.mcp import remote_app  # noqa: E402
from imx_camera_toolkit._internal.mcp.remote_auth import RemoteOAuthConfig  # noqa: E402

_RESOURCE = "https://camera.example/mcp"
_ISSUER = "https://issuer.example"
_METADATA = "https://camera.example/.well-known/oauth-protected-resource/mcp"
_OBSERVER = "mcp:camera:status"
_SNAPSHOT = "mcp:snapshot:read"
_HEADERS = {
    "MCP-Protocol-Version": "2026-07-28",
    "Accept": "application/json, text/event-stream",
}


class CameraFixture:
    """Count reads and reject unexpected camera operations."""

    stats_reads = 0

    def stats(self) -> CameraStats:
        """Return cached diagnostics."""
        self.stats_reads += 1
        return CameraStats(
            1, 0, 30.0, None, 0, 0, True, state="running", has_published_frame=True
        )


class IssuerFixture:
    """Issue mutable synthetic introspection claims keyed by test credentials."""

    def __init__(self) -> None:
        """Create a short-lived identity for the test credentials."""
        now = int(time.time())
        self.identity = {
            "active": True,
            "iss": _ISSUER,
            "aud": _RESOURCE,
            "sub": "test-subject",
            "client_id": "test-client",
            "token_type": "Bearer",
            "iat": now - 60,
            "exp": now + 120,
        }
        self.replies: dict[str, httpx2.Response] = {}
        self.received: list[str] = []

    def reply(self, token: str, **claims: object) -> None:
        """Register a fresh synthetic response."""
        self.replies[token] = httpx2.Response(200, json={**self.identity, **claims})

    def introspect(self, request: httpx2.Request) -> httpx2.Response:
        """Verify credentials are sent only to the configured issuer endpoint."""
        assert str(request.url) == f"{_ISSUER}/introspect"
        assert request.method == "POST"
        assert request.headers["authorization"] == "Basic cnM6cnMtc2VjcmV0"
        form = parse_qs(request.content.decode())
        assert form["token_type_hint"] == ["access_token"]
        token = form["token"][0]
        self.received.append(token)
        return self.replies.get(token, httpx2.Response(200, json={"active": False}))


def _config() -> RemoteOAuthConfig:
    """Return the explicit HTTPS resource and issuer mapping for the fixture."""
    return RemoteOAuthConfig(
        _RESOURCE, _ISSUER, f"{_ISSUER}/introspect", "rs", "rs-secret"
    )


@asynccontextmanager
async def _running(
    patch: pytest.MonkeyPatch,
    camera: CameraFixture,
    issuer: IssuerFixture,
) -> AsyncIterator[httpx2.AsyncClient]:
    """Enter the real ASGI lifespan with an in-process issuer transport."""
    client_type = httpx2.AsyncClient
    patch.setattr(
        remote_app,
        "httpx2",
        SimpleNamespace(
            AsyncClient=partial(
                client_type, transport=httpx2.MockTransport(issuer.introspect)
            ),
            Limits=httpx2.Limits,
        ),
    )
    host = MCPHost(
        CameraReadAdapter(camera, backend="cpu"), CameraSnapshotAdapter(None)
    )
    app = remote_app.create_remote_app(
        host,
        _config(),
        enabled_tools={"camera_status", "camera_capabilities", "camera_snapshot"},
    )
    async with (
        app.router.lifespan_context(app),
        client_type(
            transport=httpx2.ASGITransport(app=app), base_url=_RESOURCE
        ) as client,
    ):
        yield client


async def _rpc(
    client: httpx2.AsyncClient,
    method: str,
    *,
    credential: str | None = None,
    tool: str | None = None,
) -> httpx2.Response:
    """Send a current-revision MCP request on an existing HTTP client."""
    headers = {**_HEADERS, "MCP-Method": method}
    if tool is not None:
        headers["MCP-Name"] = tool
    if credential is not None:
        headers["Authorization"] = f"Bearer {credential}"
    return await client.post(
        _RESOURCE,
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": {
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    "io.modelcontextprotocol/clientCapabilities": {},
                },
                **({"name": tool, "arguments": {}} if tool is not None else {}),
            },
        },
    )


def test_remote_discovery_and_sdk_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Discover the issuer and use the pinned client with a verified bearer."""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async def check() -> None:
        camera = CameraFixture()
        issuer = IssuerFixture()
        issuer.reply("observer", scope=_OBSERVER)
        async with _running(monkeypatch, camera, issuer) as client:
            metadata = await client.get(_METADATA)
            assert metadata.status_code == 200
            assert metadata.json() == {
                "resource": _RESOURCE,
                "authorization_servers": [_ISSUER],
                "scopes_supported": [_OBSERVER],
                "bearer_methods_supported": ["header"],
            }
            client.headers["Authorization"] = "Bearer observer"
            async with (
                streamable_http_client(_RESOURCE, http_client=client) as streams,
                ClientSession(
                    streams[0], streams[1], read_timeout_seconds=2.0
                ) as session,
            ):
                await session.discover()
                assert {t.name for t in (await session.list_tools()).tools} == {
                    "camera_status",
                    "camera_capabilities",
                }
                result = await session.call_tool("camera_status")
                assert not result.is_error
                assert result.structured_content is not None
            assert camera.stats_reads == 1

    asyncio.run(asyncio.wait_for(check(), 5.0))


def test_remote_denials_and_rotation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deny invalid credentials and refresh grants on each request."""

    async def check() -> None:
        camera = CameraFixture()
        issuer = IssuerFixture()
        invalid: dict[str, dict[str, object]] = {
            "expired": {"exp": int(time.time())},
            "future": {"nbf": int(time.time()) + 60},
            "wrong-issuer": {"iss": "https://another.example"},
            "wrong-audience": {"aud": "https://preview.example"},
            "shared-audience": {"aud": [_RESOURCE, "https://preview.example"]},
            "wrong-type": {"token_type": "Refresh"},
            "invalid-scope": {"scope": f"{_OBSERVER}\t{_SNAPSHOT}"},
        }
        for token, claims in invalid.items():
            issuer.reply(token, **({"scope": _OBSERVER} | claims))
        issuer.reply("admin", scope="admin camera:read stream:read")
        issuer.reply("observer", scope=_OBSERVER)
        issuer.reply("snapshot", scope=_SNAPSHOT, aud=[_RESOURCE])
        async with _running(monkeypatch, camera, issuer) as client:
            missing = await _rpc(client, "tools/list")
            assert missing.status_code == 401
            assert missing.headers["www-authenticate"] == (
                f'Bearer resource_metadata="{_METADATA}", scope="{_OBSERVER}"'
            )
            malformed = await _rpc(client, "tools/list", credential="contains spaces")
            assert malformed.status_code == 401
            assert 'error="invalid_token"' in malformed.headers["www-authenticate"]
            assert issuer.received == []
            for token in (*invalid, "unknown-token"):
                denied = await _rpc(
                    client, "tools/call", credential=token, tool="camera_status"
                )
                assert denied.status_code == 401
                assert 'error="invalid_token"' in denied.headers["www-authenticate"]
                assert denied.headers["cache-control"] == "no-store"

            for token, expected in (("admin", []), ("snapshot", ["camera_snapshot"])):
                visible = await _rpc(client, "tools/list", credential=token)
                assert visible.status_code == 200, visible.text
                assert [
                    item["name"] for item in visible.json()["result"]["tools"]
                ] == expected
            denied = await _rpc(
                client, "tools/call", credential="snapshot", tool="camera_status"
            )
            assert denied.status_code == 403
            assert denied.headers["www-authenticate"] == (
                f'Bearer resource_metadata="{_METADATA}", '
                f'error="insufficient_scope", scope="{_OBSERVER}"'
            )
            assert camera.stats_reads == 0

            assert (
                await _rpc(
                    client, "tools/call", credential="observer", tool="camera_status"
                )
            ).status_code == 200
            issuer.replies["observer"] = httpx2.Response(200, json={"active": False})
            assert (
                await _rpc(client, "tools/list", credential="observer")
            ).status_code == 401
            issuer.reply("observer-rotated", scope=_OBSERVER)
            assert (
                await _rpc(
                    client,
                    "tools/call",
                    credential="observer-rotated",
                    tool="camera_status",
                )
            ).status_code == 200
            assert camera.stats_reads == 2

    asyncio.run(asyncio.wait_for(check(), 5.0))


def test_remote_boundary_and_issuer_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject wrong ingress and fail closed on untrustworthy issuer responses."""

    async def check() -> None:
        camera = CameraFixture()
        issuer = IssuerFixture()
        issuer.replies["unavailable"] = httpx2.Response(503)
        issuer.replies["redirected"] = httpx2.Response(
            307, headers={"Location": "https://other.example/"}
        )
        issuer.replies["malformed"] = httpx2.Response(200, json={"active": "true"})
        issuer.replies["duplicate"] = httpx2.Response(
            200,
            content=b'{"active":false,"active":true}',
            headers={"Content-Type": "application/json"},
        )
        async with _running(monkeypatch, camera, issuer) as client:
            for headers, status in (
                ({"Host": "elsewhere.example"}, 421),
                ({"Origin": "https://elsewhere.example"}, 403),
                ({"Cookie": "session=observer", "X-Forwarded-User": "observer"}, 401),
                ({"Authorization": "Basic Zml4dHVyZQ=="}, 401),
                ({"Authorization": "Bearer"}, 400),
            ):
                response = await client.post(_RESOURCE, headers=headers, json={})
                assert response.status_code == status
            denied = await client.post(f"{_RESOURCE}?access_token=observer", json={})
            assert denied.status_code == 400
            duplicated = await client.post(
                _RESOURCE,
                headers=[
                    ("Authorization", "Bearer first"),
                    ("Authorization", "Bearer second"),
                ],
                json={},
            )
            assert duplicated.status_code == 400
            assert issuer.received == []
            for token in issuer.replies:
                failure = await _rpc(
                    client, "tools/call", credential=token, tool="camera_status"
                )
                assert failure.status_code == 503
                assert failure.headers["cache-control"] == "no-store"
            assert camera.stats_reads == 0

    asyncio.run(asyncio.wait_for(check(), 5.0))


@pytest.mark.parametrize(
    "values",
    [
        {"resource_uri": "http://camera.example/mcp"},
        {"resource_uri": "https://camera.example/mcp?secret=1"},
        {"resource_uri": "https://camera.example/{route}"},
        {"introspection_uri": "https://elsewhere.example/introspect"},
        {"client_secret": ""},
        {"allowed_origins": ("https://camera.example/*",)},
    ],
)
def test_invalid_remote_oauth_configuration(values: dict[str, object]) -> None:
    """Reject ambiguous or incomplete configuration before entering the host."""
    with pytest.raises(ValueError):
        replace(_config(), **values)  # type: ignore[arg-type]
