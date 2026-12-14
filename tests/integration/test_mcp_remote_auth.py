"""Verify remote MCP authorization with a synthetic OAuth issuer and camera."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable, Collection
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from urllib.parse import parse_qs
from uuid import UUID

import pytest

from imx_camera_toolkit import CameraStats
from imx_camera_toolkit._internal.mcp.camera_adapter import CameraReadAdapter
from imx_camera_toolkit._internal.mcp.contracts import CameraSnapshot, SnapshotMetadata
from imx_camera_toolkit._internal.mcp.control_adapter import CONTROL_TOOL, ControlPolicy
from imx_camera_toolkit._internal.mcp.errors import MCPError
from imx_camera_toolkit._internal.mcp.host import MCPHost
from imx_camera_toolkit._internal.mcp.inference_adapter import InferenceReadAdapter
from imx_camera_toolkit._internal.mcp.inference_serialization import (
    InferencePayloadSerializer,
    JSONValue,
)
from imx_camera_toolkit._internal.mcp.remote_limits import (
    MAX_BODY_BYTES,
    AdmissionDenied,
    RemoteAdmission,
)
from imx_camera_toolkit._internal.mcp.snapshot_adapter import CameraSnapshotAdapter
from imx_camera_toolkit._internal.mcp.telemetry import AuditEvent, RemoteTelemetry
from imx_camera_toolkit.camera_control import CameraController
from imx_camera_toolkit.inference import InferenceResult

pytest.importorskip("mcp")
if TYPE_CHECKING:
    import httpx2
    from starlette.applications import Starlette
    from starlette.types import Message, Scope
else:
    httpx2 = pytest.importorskip("httpx2")

from imx_camera_toolkit._internal.mcp import remote_app, sdk_server  # noqa: E402
from imx_camera_toolkit._internal.mcp.remote_auth import (  # noqa: E402
    RemoteOAuthConfig,
    RemotePrincipal,
    TokenIntrospector,
)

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


def _audit_records(caplog: pytest.LogCaptureFixture) -> list[dict[str, object]]:
    """Read only records from the dedicated audit logger."""
    return [
        cast(dict[str, object], json.loads(record.getMessage()))
        for record in caplog.records
        if record.name == "imx_camera_toolkit.mcp.audit"
    ]


@asynccontextmanager
async def _running_app(
    patch: pytest.MonkeyPatch,
    issuer: IssuerFixture,
    host: MCPHost,
    *,
    control_policy: ControlPolicy | None = None,
    audit_sink: Callable[[AuditEvent], None] | None = None,
    tools: Collection[str] = (
        "camera_status",
        "camera_capabilities",
        "camera_snapshot",
    ),
) -> AsyncIterator[Starlette]:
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
    app = remote_app.create_remote_app(
        host,
        _config(),
        enabled_tools=tools,
        control_policy=control_policy,
        control_audit_sink=audit_sink,
    )
    async with app.router.lifespan_context(app):
        yield app


@asynccontextmanager
async def _running(
    patch: pytest.MonkeyPatch, camera: CameraFixture, issuer: IssuerFixture
) -> AsyncIterator[httpx2.AsyncClient]:
    """Call the lifespan-managed app through the HTTP client."""
    host = MCPHost(
        CameraReadAdapter(camera, backend="cpu"), CameraSnapshotAdapter(None)
    )
    async with (
        _running_app(patch, issuer, host) as app,
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url=_RESOURCE
        ) as client,
    ):
        yield client


def _rpc_request(
    method: str,
    *,
    credential: str | None = None,
    tool: str | None = None,
    arguments: dict[str, object] | None = None,
) -> httpx2.Request:
    """Build a current-revision MCP request for the HTTP or raw ASGI tests."""
    headers = {**_HEADERS, "MCP-Method": method}
    if tool is not None:
        headers["MCP-Name"] = tool
    if credential is not None:
        headers["Authorization"] = f"Bearer {credential}"
    return httpx2.Request(
        "POST",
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
                **(
                    {"name": tool, "arguments": arguments or {}}
                    if tool is not None
                    else {}
                ),
            },
        },
    )


async def _rpc(
    client: httpx2.AsyncClient,
    method: str,
    *,
    credential: str | None = None,
    tool: str | None = None,
) -> httpx2.Response:
    """Send a current-revision request on an existing client."""
    return await client.send(_rpc_request(method, credential=credential, tool=tool))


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
        issuer.reply("preview", scope="mcp:preview:read")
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

            for token, expected in (
                ("admin", []),
                ("preview", []),
                ("snapshot", ["camera_snapshot"]),
            ):
                visible = await _rpc(client, "tools/list", credential=token)
                assert visible.status_code == 200, visible.text
                assert [
                    item["name"] for item in visible.json()["result"]["tools"]
                ] == expected
            unknown = await _rpc(
                client, "tools/call", credential="preview", tool="preview_get_url"
            )
            assert unknown.json()["error"]["code"] == -32602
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
            issuer.reply("observer", scope=_SNAPSHOT)
            reduced = await _rpc(client, "tools/list", credential="observer")
            assert [item["name"] for item in reduced.json()["result"]["tools"]] == [
                "camera_snapshot"
            ]
            assert (
                await _rpc(
                    client, "tools/call", credential="observer", tool="camera_status"
                )
            ).status_code == 403
            assert camera.stats_reads == 1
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


def test_remote_body_and_wire_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bound declared and streamed input before issuer calls and final output."""

    async def check() -> None:
        camera = CameraFixture()
        issuer = IssuerFixture()
        issuer.reply("observer", scope=_OBSERVER)
        request = _rpc_request(
            "tools/call", credential="observer", tool="camera_status"
        )
        headers = {
            name: value
            for name, value in request.headers.items()
            if name != "content-length"
        }
        body = request.content.ljust(MAX_BODY_BYTES, b" ")

        async def oversized() -> AsyncIterator[bytes]:
            """Cross the limit in a second chunk without a declared length."""
            yield body
            yield b" "
            pytest.fail("oversized upload was read after crossing the limit")

        async with _running(monkeypatch, camera, issuer) as client:
            for content in (body + b" ", oversized()):
                rejected = await client.post(
                    _RESOURCE, headers=headers, content=content
                )
                assert rejected.status_code == 413
                assert rejected.headers["cache-control"] == "no-store"
            assert not issuer.received
            assert camera.stats_reads == 0

            accepted = await client.post(_RESOURCE, headers=headers, content=body)
            assert accepted.status_code == 200
            assert accepted.json()["result"]["isError"] is False
            assert camera.stats_reads == 1

            monkeypatch.setattr(remote_app, "MAX_RESPONSE_BYTES", 128)
            rejected = await _rpc(
                client, "tools/call", credential="observer", tool="camera_status"
            )
            assert rejected.status_code == 500
            assert rejected.json() == {"error": "payload_too_large"}
            assert rejected.headers["cache-control"] == "no-store"

    asyncio.run(asyncio.wait_for(check(), 5))


@pytest.mark.parametrize("phase", ["upload", "issuer"])
def test_remote_request_deadline(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, phase: str
) -> None:
    """Bound slow input or issuer waits and return admission to the app."""

    async def check() -> None:
        camera = CameraFixture()
        issuer = IssuerFixture()
        issuer.reply("observer", scope=_OBSERVER)
        request = _rpc_request(
            "tools/call", credential="observer", tool="camera_status"
        )
        stalled = asyncio.Event()
        original_verify = TokenIntrospector.verify

        async def upload() -> AsyncIterator[bytes]:
            """Suspend an incomplete body until the application stops reading."""
            yield b"{"
            stalled.set()
            await asyncio.Future[None]()

        async def verify(
            introspector: TokenIntrospector, credential: str
        ) -> RemotePrincipal | None:
            """Suspend the issuer exchange for one credential."""
            if credential == "slow":
                stalled.set()
                await asyncio.Future[None]()
            return await original_verify(introspector, credential)

        async with _running(monkeypatch, camera, issuer) as client:
            with monkeypatch.context() as patch:
                if phase == "upload":
                    patch.setattr(remote_app, "UPLOAD_SECONDS", 0.1)
                    response = await client.post(
                        _RESOURCE,
                        headers={"Authorization": "Bearer observer"},
                        content=upload(),
                    )
                    assert response.status_code == 408
                else:
                    patch.setattr(remote_app, "REQUEST_SECONDS", 0.1)
                    patch.setattr(TokenIntrospector, "verify", verify)
                    response = await _rpc(client, "tools/list", credential="slow")
                    assert response.status_code == 504
                assert stalled.is_set()
                assert response.headers["cache-control"] == "no-store"
                assert issuer.received == []
                event = _audit_records(caplog)[-1]
                assert event["outcome"] == "timed_out"
                assert event["request_id"] == response.headers["x-request-id"]
            assert (await client.send(request)).status_code == 200
            assert camera.stats_reads == 1

    with caplog.at_level(logging.INFO, logger="imx_camera_toolkit.mcp.audit"):
        asyncio.run(asyncio.wait_for(check(), 5))


def test_remote_rate_shares_subject_across_credentials(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Charge authenticated attempts to the verified subject across client IDs."""

    async def check() -> None:
        camera = CameraFixture()
        issuer = IssuerFixture()
        issuer.reply("first", scope=_OBSERVER)
        issuer.reply("rotated", scope=_OBSERVER, client_id="other-client")
        issuer.reply("second", scope=_OBSERVER, sub="other-subject")
        now = 0
        monkeypatch.setattr(
            remote_app, "RemoteAdmission", partial(RemoteAdmission, lambda: now)
        )
        async with _running(monkeypatch, camera, issuer) as client:
            for _ in range(16):
                assert (
                    await _rpc(client, "tools/list", credential="first")
                ).status_code == 200
            response = await _rpc(
                client, "tools/call", credential="rotated", tool="camera_status"
            )
            assert response.status_code == 429
            assert response.headers["retry-after"] == "1"
            assert response.headers["cache-control"] == "no-store"
            events = _audit_records(caplog)
            assert events[-1]["outcome"] == "limited"
            assert events[-1]["stage"] == "subject"
            assert events[-1]["principal"] == events[0]["principal"]
            assert events[-1]["request_id"] == response.headers["x-request-id"]
            assert camera.stats_reads == 0
            assert (
                await _rpc(
                    client, "tools/call", credential="second", tool="camera_status"
                )
            ).status_code == 200
            now += 1_000_000_000
            assert (
                await _rpc(
                    client, "tools/call", credential="rotated", tool="camera_status"
                )
            ).status_code == 200
            assert camera.stats_reads == 2

    with caplog.at_level(logging.INFO, logger="imx_camera_toolkit.mcp.audit"):
        asyncio.run(asyncio.wait_for(check(), 5))


def test_remote_admission_caps_and_expiration() -> None:
    """Bound ingress, global work and principal state with a controlled clock."""
    now = 0
    admission = RemoteAdmission(lambda: now)
    for _ in range(32):
        admission.enter_ingress()
        admission.leave_ingress()
    with pytest.raises(AdmissionDenied) as rate:
        admission.enter_ingress()
    assert rate.value.status == 429

    now += 1_000_000_000
    for _ in range(16):
        admission.enter_ingress()
    with pytest.raises(AdmissionDenied) as incoming:
        admission.enter_ingress()
    assert incoming.value.status == 503
    admission.leave_ingress()
    admission.enter_ingress()

    principals = [
        RemotePrincipal(_ISSUER, str(subject), "client", frozenset(), 1)
        for subject in range(257)
    ]
    for principal in principals[:-1]:
        admission.charge(principal)
    with pytest.raises(AdmissionDenied) as entries:
        admission.charge(principals[-1])
    assert entries.value.status == 503

    slots = [admission.reserve(principal, None, 0) for principal in principals[:8]]
    with pytest.raises(AdmissionDenied) as active:
        admission.reserve(principals[8], None, 0)
    assert active.value.status == 503
    slots[-1].close()
    admission.reserve(principals[8], None, 0).close()

    now += 60_000_000_000
    admission.charge(principals[-1])
    same_principal = admission.reserve(principals[0], None, 0)
    with pytest.raises(AdmissionDenied) as own_slots:
        admission.reserve(principals[0], None, 0)
    assert own_slots.value.status == 429
    same_principal.close()
    for slot in slots:
        slot.close()


@pytest.mark.parametrize("disconnect", [True, False])
def test_remote_snapshot_slot_survives_early_http_exit(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, disconnect: bool
) -> None:
    """Keep a snapshot slot through delayed cancellation cleanup."""

    async def check() -> None:
        camera = CameraFixture()
        issuer = IssuerFixture()
        issuer.reply("first", scope=f"{_SNAPSHOT} {_OBSERVER}")
        issuer.reply("rotated", scope=_SNAPSHOT)
        issuer.reply("second", scope=_SNAPSHOT, sub="other-subject")
        issued = asyncio.Queue[asyncio.Task[CameraSnapshot]]()
        draining = asyncio.Event()
        release = asyncio.Event()
        disconnected = asyncio.Event()

        class Snapshots(CameraSnapshotAdapter):
            """Block one read and report subsequent adapter admissions."""

            calls = 0

            async def snapshot(
                self, arguments: object = None, *, deadline_ns: int | None = None
            ) -> CameraSnapshot:
                """Keep the first read occupied until its cleanup is released."""
                self.calls += 1
                if self.calls == 1:
                    task = asyncio.current_task()
                    assert task is not None
                    issued.put_nowait(task)
                    try:
                        await asyncio.Future[None]()
                    finally:
                        draining.set()
                        await asyncio.wait_for(release.wait(), 3)
                raise MCPError("snapshot_unavailable", reason="no_frame")

        snapshots = Snapshots(None)
        host = MCPHost(CameraReadAdapter(camera), snapshots)

        async with (
            _running_app(monkeypatch, issuer, host) as app,
            httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as client,
        ):
            call = partial(_rpc, client, "tools/call", tool="camera_snapshot")
            request = _rpc_request(
                "tools/call", credential="first", tool="camera_snapshot"
            )
            received = False

            async def receive() -> Message:
                """Return the POST and let the test disconnect it after dispatch."""
                nonlocal received
                if not received:
                    received = True
                    return {"type": "http.request", "body": request.content}
                await disconnected.wait()
                return {"type": "http.disconnect"}

            async def send(_: Message) -> None:
                """A disconnected client should receive no response."""
                pytest.fail("response sent to disconnected client")

            scope: Scope = {
                "type": "http",
                "method": "POST",
                "scheme": "https",
                "http_version": "1.1",
                "path": "/mcp",
                "query_string": b"",
                "headers": [(key.lower(), value) for key, value in request.headers.raw],
            }
            first = asyncio.create_task(
                app(scope, receive, send) if disconnect else call(credential="first")
            )
            try:
                job = await asyncio.wait_for(issued.get(), 2)
                assert (await call(credential="rotated")).status_code == 429
                other = await call(credential="second")
                assert other.status_code == 200
                assert (
                    json.loads(other.json()["result"]["content"][0]["text"])["code"]
                    == "snapshot_unavailable"
                )
                assert snapshots.calls == 2

                if disconnect:
                    disconnected.set()
                response = await asyncio.wait_for(first, 2)
                event = _audit_records(caplog)[-1]
                assert event["tool"] == "camera_snapshot"
                if disconnect:
                    assert response is None
                    assert event["outcome"] == "cancelled"
                else:
                    assert isinstance(response, httpx2.Response)
                    assert response.status_code == 200
                    assert event["outcome"] == "timed_out"
                    assert event["request_id"] == response.headers["x-request-id"]
                    assert (
                        json.loads(response.json()["result"]["content"][0]["text"])[
                            "code"
                        ]
                        == "request_timeout"
                    )
                await asyncio.wait_for(draining.wait(), 2)
                assert (await call(credential="rotated")).status_code == 429
                assert snapshots.calls == 2
                release.set()
                with suppress(asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(job), 2)
                assert (await call(credential="rotated")).status_code == 200
                assert snapshots.calls == 3
            finally:
                release.set()
                if not first.done():
                    first.cancel()
                    await asyncio.gather(first, return_exceptions=True)

    with caplog.at_level(logging.INFO, logger="imx_camera_toolkit.mcp.audit"):
        asyncio.run(asyncio.wait_for(check(), 8))


def test_remote_mapper_slot_survives_tool_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain the one physical mapper slot while other tools remain available."""

    async def check() -> None:
        camera = CameraFixture()
        issuer = IssuerFixture()
        scope = f"{_OBSERVER} mcp:inference:read"
        issuer.reply("first", scope=scope)
        issuer.reply("second", scope=scope, sub="other-subject")
        release = threading.Event()

        class Cached:
            """Expose one current result without launching an inference worker."""

            @property
            def latest_result(self) -> InferenceResult:
                """Return a fresh sample with no raw tensors."""
                return InferenceResult(1, time.monotonic_ns(), 1, ())

        def map_result(_: InferenceResult) -> dict[str, JSONValue]:
            """Hold the worker independently of the client deadline."""
            assert release.wait(4)
            return {"ready": True}

        host = MCPHost(
            CameraReadAdapter(camera),
            CameraSnapshotAdapter(None),
            inference_adapter=InferenceReadAdapter(Cached()),
            inference_serializer=InferencePayloadSerializer(
                "camera", "model", "test.v1", map_result
            ),
        )
        async with (
            _running_app(
                monkeypatch, issuer, host, tools={"inference_latest", "camera_status"}
            ) as app,
            httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as client,
        ):
            latest = partial(_rpc, client, "tools/call", tool="inference_latest")
            try:
                timeout = await latest(credential="first")
                assert timeout.status_code == 200
                assert (
                    json.loads(timeout.json()["result"]["content"][0]["text"])["code"]
                    == "request_timeout"
                )
                assert (await latest(credential="first")).status_code == 429
                assert (await latest(credential="second")).status_code == 503
                assert (
                    await _rpc(
                        client, "tools/call", credential="second", tool="camera_status"
                    )
                ).status_code == 200
                mapping = host._mapping
                assert mapping is not None and not mapping.done()
                release.set()
                await asyncio.wait_for(asyncio.shield(mapping), 2)
                result = await latest(credential="second")
                assert result.status_code == 200
                assert result.json()["result"]["structuredContent"]["payload"] == {
                    "ready": True
                }
            finally:
                release.set()

    asyncio.run(asyncio.wait_for(check(), 8))


def test_remote_audit_redacts_request_result_and_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Correlate allowlisted outcomes without retaining request or result data."""

    async def check() -> None:
        issuer = IssuerFixture()
        issuer.reply(
            "secret-bearer",
            scope=f"{_SNAPSHOT} mcp:inference:read",
            sub="private-subject",
        )
        issuer.reply(
            "secret-rotated",
            scope=_SNAPSHOT,
            sub="private-subject",
            client_id="private-client",
        )
        jpeg = b"private-jpeg"
        image = base64.b64encode(jpeg).decode()
        sdk_logger = logging.getLogger("mcp.server._streamable_http_modern")

        class Snapshots(CameraSnapshotAdapter):
            """Return a synthetic JPEG with matching metadata."""

            async def snapshot(
                self, arguments: object = None, *, deadline_ns: int | None = None
            ) -> CameraSnapshot:
                """Return the marker image used to check diagnostic redaction."""
                return CameraSnapshot(
                    SnapshotMetadata(1, 1, None, len(jpeg), 1, 0), jpeg
                )

        class Cached:
            """Expose a cached result without launching an inference worker."""

            @property
            def latest_result(self) -> InferenceResult:
                """Return the synthetic inference publication."""
                return InferenceResult(1, time.monotonic_ns(), 1, ())

        def mapper(_: InferenceResult) -> dict[str, JSONValue]:
            """Return private mapped data or raise with a private model path."""
            if fail_mapper:
                raise RuntimeError("/private/mapper-model.onnx")
            return {"result": "private-mapped-value"}

        def sdk_failure(**_: object) -> None:
            """Emit and raise the private exception at the SDK boundary."""
            try:
                raise RuntimeError("/private/sdk-model.onnx")
            except RuntimeError:
                sdk_logger.exception("private-sdk-message")
                raise

        fail_mapper = False
        host = MCPHost(
            CameraReadAdapter(CameraFixture()),
            Snapshots(None),
            inference_adapter=InferenceReadAdapter(Cached()),
            inference_serializer=InferencePayloadSerializer(
                "camera", "model", "test.v1", mapper
            ),
        )
        async with (
            _running_app(
                monkeypatch,
                issuer,
                host,
                tools={"camera_status", "camera_snapshot", "inference_latest"},
            ) as app,
            httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as client,
        ):
            denied = await _rpc(
                client, "tools/call", credential="secret-bearer", tool="camera_status"
            )
            assert denied.status_code == 403
            snapshot = partial(
                _rpc,
                client,
                "tools/call",
                credential="secret-rotated",
                tool="camera_snapshot",
            )
            success = await snapshot()
            assert success.json()["result"]["content"][1]["data"] == image
            latest = partial(
                _rpc,
                client,
                "tools/call",
                credential="secret-bearer",
                tool="inference_latest",
            )
            mapped = await latest()
            assert mapped.json()["result"]["structuredContent"]["payload"] == {
                "result": "private-mapped-value"
            }
            fail_mapper = True
            mapper_failed = await latest()
            assert "internal_error" in mapper_failed.text
            with monkeypatch.context() as patch:
                patch.setattr(sdk_server, "JSONRPCResponse", sdk_failure)
                failed = await snapshot()
                assert failed.json()["error"]["code"] == -32603

            request = _rpc_request(
                "tools/call", credential="secret-bearer", tool="private-tool"
            )
            payload = json.loads(request.content)
            payload["id"] = "private-rpc-id"
            payload["params"]["arguments"] = {"prompt": "private-prompt"}
            headers = dict(request.headers)
            del headers["content-length"]
            headers["x-request-id"] = "private-caller-id"
            unknown = await client.post(_RESOURCE, headers=headers, json=payload)
            assert unknown.json()["error"]["code"] == -32602
            unauthenticated = await _rpc(client, "tools/call", tool="camera_status")
            assert unauthenticated.status_code == 401

            events = _audit_records(caplog)
            responses = [
                denied,
                success,
                mapped,
                mapper_failed,
                failed,
                unknown,
                unauthenticated,
            ]
            ids = [response.headers["x-request-id"] for response in responses]
            assert len(set(ids)) == len(responses)
            assert all(UUID(value).version == 4 for value in ids)
            assert [event["request_id"] for event in events] == ids
            assert [event["outcome"] for event in events] == [
                "denied",
                "completed",
                "completed",
                "failed",
                "failed",
                "invalid",
                "denied",
            ]
            pseudonym = events[0]["principal"]
            assert isinstance(pseudonym, str) and len(pseudonym) == 32
            assert all(event["principal"] == pseudonym for event in events[:-1])
            assert events[-1]["principal"] is None
            assert events[0]["tool"] == "camera_status"
            assert events[-2]["tool"] is None
            assert events[-2]["operation"] == "tool_call"
            assert all(event.keys() == events[0].keys() for event in events)
            telemetry = cast(RemoteTelemetry, app.state.telemetry)
            metrics = telemetry.snapshot()
            assert sum(metric.count for metric in metrics) == len(events)
            assert all(
                sum(metric.duration_bucket_counts) == metric.count for metric in metrics
            )
            for marker in (
                "secret-bearer",
                "secret-rotated",
                "rs-secret",
                "private-subject",
                "private-client",
                "private-tool",
                "private-rpc-id",
                "private-prompt",
                "private-caller-id",
                "private-jpeg",
                "private-mapped-value",
                "/private/mapper-model.onnx",
                "/private/sdk-model.onnx",
                "private-sdk-message",
                image,
            ):
                assert marker not in caplog.text
                assert marker not in repr(metrics)
            assert pseudonym not in repr(metrics)

    with caplog.at_level(logging.DEBUG):
        asyncio.run(asyncio.wait_for(check(), 5))


def test_remote_live_control_authorization_and_audit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforce discovery, grant and write policy through the real SDK route."""

    async def check() -> None:
        issuer = IssuerFixture()
        issuer.reply("operator", scope="mcp:camera:control")
        issuer.reply("observer", scope=_OBSERVER)
        host = MCPHost(
            CameraReadAdapter(CameraFixture(), backend="cpu"),
            CameraSnapshotAdapter(None),
        )
        events: list[AuditEvent] = []
        controller = CameraController(runtime_handler=lambda update: None)
        policy = ControlPolicy(controller, 60000, gain=(1, 8))
        with pytest.raises(ValueError):
            remote_app.create_remote_app(
                host, _config(), enabled_tools=[CONTROL_TOOL], control_policy=policy
            )
        with pytest.raises(ValueError):
            sdk_server.create_camera_server(host, enabled_tools=[CONTROL_TOOL])
        async with (
            _running_app(
                monkeypatch,
                issuer,
                host,
                tools=[CONTROL_TOOL],
                control_policy=policy,
                audit_sink=events.append,
            ) as app,
            httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app), base_url=_RESOURCE
            ) as client,
        ):
            listed = await _rpc(client, "tools/list", credential="observer")
            assert listed.json()["result"]["tools"] == []
            denied = await _rpc(
                client, "tools/call", credential="observer", tool=CONTROL_TOOL
            )
            assert denied.status_code == 403 and not events
            listed = await _rpc(client, "tools/list", credential="operator")
            (tool,) = listed.json()["result"]["tools"]
            assert tool["name"] == CONTROL_TOOL
            assert set(tool["inputSchema"]["properties"]["controls"]["properties"]) == {
                "gain"
            }
            cases: list[tuple[dict[str, object], str]] = [
                ({"gain": 2}, "applied"),
                ({"gain": 2}, "unchanged"),
                ({"gain": None}, "permission_denied"),
                ({"gain": 3}, "rate_limited"),
                ({"exposure_us": 10}, "invalid_argument"),
            ]
            for values, expected in cases:
                response = await client.send(
                    _rpc_request(
                        "tools/call",
                        credential="operator",
                        tool=CONTROL_TOOL,
                        arguments={"controls": values},
                    )
                )
                result = response.json()["result"]
                if result["isError"]:
                    assert json.loads(result["content"][0]["text"])["code"] == expected
                else:
                    assert result["structuredContent"] == {
                        "camera_id": "primary",
                        "schema_version": 1,
                        "outcome": expected,
                        "settings": {"gain": 2},
                        "restart_required": False,
                        "revision": 1,
                    }
                intent, final = events[-2:]
                assert intent.control_fields == (("gain",) if "gain" in values else ())
                assert intent.principal and intent.principal == final.principal
                assert (
                    intent.request_id
                    == final.request_id
                    == response.headers["x-request-id"]
                )
            assert [event.outcome for event in events[1::2]] == [
                "completed",
                "completed",
                "denied",
                "limited",
                "invalid",
            ]
            assert events[1].control_fields == ("gain",)
            assert events[3].control_fields == ()
            assert controller.revision == 1

    asyncio.run(asyncio.wait_for(check(), 5))
