"""Compose the authenticated, stateless MCP resource server."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import anyio
import httpx2
from mcp.server import ServerRequestContext
from mcp.server.auth.routes import (
    build_resource_metadata_url,
    create_protected_resource_routes,
)
from mcp.server.streamable_http_manager import (
    StreamableHTTPASGIApp,
    StreamableHTTPSessionManager,
)
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import AnyHttpUrl, ConfigDict, TypeAdapter
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import require_sdk_version
from .host import MCPHost
from .remote_auth import (
    IssuerUnavailable,
    RemoteOAuthConfig,
    RemotePrincipal,
    TokenIntrospector,
    decode_security_json,
    valid_bearer_token,
)
from .remote_limits import (
    MAX_BODY_BYTES,
    MAX_RESPONSE_BYTES,
    REQUEST_SECONDS,
    UPLOAD_SECONDS,
    AdmissionDenied,
    RemoteAdmission,
    RemoteRequest,
)
from .sdk_server import DEFAULT_TOOLS, OBSERVER_SCOPE, create_camera_server, tool_scopes

_PROTOCOL_VERSION = "2026-07-28"
_REQUEST_KEY = "imx_mcp_request"


def _remote_request(context: ServerRequestContext[object]) -> RemoteRequest | None:
    """Retrieve the verified identity and admission for this SDK request."""
    request = context.request
    if isinstance(request, Request):
        admission = request.scope.get(_REQUEST_KEY)
        if isinstance(admission, RemoteRequest):
            return admission
    return None


class _RemoteAccess:
    """Check the HTTP boundary before forwarding requests to the SDK."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        config: RemoteOAuthConfig,
        scopes: dict[str, str],
        metadata_url: AnyHttpUrl,
        admission: RemoteAdmission,
    ) -> None:
        """Bind resource policy and budgets shared by this app."""
        uri = urlsplit(config.resource_uri)
        self.app = app
        self.resource_path = uri.path
        self.metadata_path = urlsplit(str(metadata_url)).path
        self.host = uri.netloc
        self.origins = frozenset(config.allowed_origins)
        self.scopes = scopes
        self.metadata_url = str(metadata_url)
        self.admission = admission

    def _reject(
        self, status: int, error: str | None = None, required: str | None = None
    ) -> Response:
        """Send a sanitized OAuth challenge and keep it out of shared caches."""
        parts = [f'resource_metadata="{self.metadata_url}"']

        if error is not None:
            parts.append(f'error="{error}"')

        if required is not None:
            parts.append(f'scope="{required}"')

        return JSONResponse(
            {} if error is None else {"error": error},
            status_code=status,
            headers={"WWW-Authenticate": "Bearer " + ", ".join(parts)},
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Bound the request lifetime before reading or authenticating it."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = False

        async def no_store(message: Message) -> None:
            """Keep principal-specific replies and denials out of caches."""
            nonlocal started

            if message["type"] == "http.response.start":
                started = True

                if scope["path"] != self.metadata_path or message["status"] != 200:
                    headers = [
                        (key, value)
                        for key, value in message.get("headers", [])
                        if key.lower() != b"cache-control"
                    ]
                    message["headers"] = headers + [(b"cache-control", b"no-store")]

            await send(message)

        deadline_ns = time.monotonic_ns() + int(REQUEST_SECONDS * 1_000_000_000)

        with anyio.move_on_after(REQUEST_SECONDS) as timeout:
            try:
                self.admission.enter_ingress()

            except AdmissionDenied as error:
                await self._overloaded(error)(scope, receive, no_store)

            else:
                try:
                    await self._route(scope, receive, no_store, deadline_ns)

                finally:
                    self.admission.leave_ingress()

        if timeout.cancelled_caught and not started:
            with anyio.move_on_after(0.1):
                await Response(status_code=504)(scope, receive, no_store)

    @staticmethod
    def _overloaded(error: AdmissionDenied) -> Response:
        """Send a retryable transport response without exposing budget state."""
        return Response(status_code=error.status, headers={"Retry-After": "1"})

    async def _route(
        self, scope: Scope, receive: Receive, send: Send, deadline_ns: int
    ) -> None:
        """Check ingress policy before opening the protected POST path."""
        headers = Headers(scope=scope)
        origins = headers.getlist("origin")
        path = scope["path"]

        if headers.getlist("host") != [self.host]:
            response = Response(status_code=421)

        elif origins and (len(origins) != 1 or origins[0] not in self.origins):
            response = Response(status_code=403)

        elif path == self.metadata_path:
            await self.app(self._without_credentials(scope), receive, send)
            return

        elif path != self.resource_path:
            response = Response(status_code=404)

        elif scope["query_string"]:
            response = self._reject(400, "invalid_request")

        else:
            await self._authenticate(scope, headers, receive, send, deadline_ns)
            return

        await response(scope, receive, send)

    async def _authenticate(
        self,
        scope: Scope,
        headers: Headers,
        receive: Receive,
        send: Send,
        deadline_ns: int,
    ) -> None:
        """Check bearer syntax, then bound the upload before introspection."""
        fields = headers.getlist("authorization")
        scheme, _, credential = (fields[0] if fields else "").partition(" ")
        token = credential.lstrip(" ")
        initial = OBSERVER_SCOPE if OBSERVER_SCOPE in self.scopes.values() else None

        if len(fields) > 1:
            response = self._reject(400, "invalid_request")

        elif scheme.lower() != "bearer":
            response = self._reject(401, required=initial)

        elif not token:
            response = self._reject(400, "invalid_request")

        elif not valid_bearer_token(token):
            response = self._reject(401, "invalid_token", initial)

        else:
            body: bytes | Response | None = b""

            if scope["method"] == "POST":
                with anyio.move_on_after(UPLOAD_SECONDS) as upload:
                    body = await self._read_body(headers, receive)

                if upload.cancelled_caught:
                    body = Response(status_code=408)

            if isinstance(body, Response):
                await body(scope, receive, send)

            elif body is not None:
                async with anyio.create_task_group() as group:
                    disconnected = anyio.Event()

                    async def watch_disconnect() -> None:
                        """Stop waiting when the peer leaves after its upload."""
                        while (await receive())["type"] != "http.disconnect":
                            await anyio.lowlevel.checkpoint()

                        disconnected.set()
                        group.cancel_scope.cancel()

                    group.start_soon(watch_disconnect)

                    try:
                        await self._verify_and_dispatch(
                            scope,
                            headers,
                            body,
                            token,
                            initial,
                            disconnected,
                            send,
                            deadline_ns,
                        )

                    finally:
                        group.cancel_scope.cancel()
            return

        await response(scope, receive, send)

    @staticmethod
    async def _read_body(headers: Headers, receive: Receive) -> bytes | Response | None:
        """Read at most the upload budget and recognize an early disconnect."""
        lengths = headers.getlist("content-length")
        declared = None

        if lengths:
            value = lengths[0]

            if len(lengths) != 1 or not value.isascii() or not value.isdecimal():
                return Response(status_code=400)

            digits = value.lstrip("0") or "0"

            if len(digits) > len(str(MAX_BODY_BYTES)) or int(digits) > MAX_BODY_BYTES:
                return Response(status_code=413)

            declared = int(digits)

        body = bytearray()

        while True:
            message = await receive()

            if message["type"] == "http.disconnect":
                return None

            chunk = message.get("body", b"")

            if len(body) + len(chunk) > MAX_BODY_BYTES:
                return Response(status_code=413)

            body.extend(chunk)

            if not message.get("more_body", False):
                if declared is not None and len(body) != declared:
                    return Response(status_code=400)

                return bytes(body)

            await anyio.lowlevel.checkpoint()

    async def _verify_and_dispatch(
        self,
        scope: Scope,
        headers: Headers,
        body: bytes,
        token: str,
        initial: str | None,
        disconnected: anyio.Event,
        send: Send,
        deadline_ns: int,
    ) -> None:
        """Apply identity and method policy before reserving SDK capacity."""
        pending = True

        async def replay() -> Message:
            """Replay the buffered POST once without competing for ASGI receives."""
            nonlocal pending

            if pending:
                pending = False
                return {"type": "http.request", "body": body, "more_body": False}

            await disconnected.wait()
            return {"type": "http.disconnect"}

        introspector = getattr(scope["app"].state, "introspector", None)

        try:
            if not isinstance(introspector, TokenIntrospector):
                raise IssuerUnavailable

            principal = await introspector.verify(token)

        except IssuerUnavailable:
            await Response(status_code=503)(scope, replay, send)
            return

        if principal is None or time.time() >= principal.expires_at:
            await self._reject(401, "invalid_token", initial)(scope, replay, send)
            return

        try:
            self.admission.charge(principal)
            response, tool = self._authorize_tool(scope, headers, body, principal)

            if response is None:
                request = self.admission.reserve(principal, tool, deadline_ns)

                try:
                    request_scope = self._without_credentials(scope)
                    request_scope[_REQUEST_KEY] = request
                    await self._send_bounded_reply(request_scope, replay, send)

                finally:
                    request.close()

                return

        except AdmissionDenied as error:
            response = self._overloaded(error)

        await response(scope, replay, send)

    def _authorize_tool(
        self, scope: Scope, headers: Headers, body: bytes, principal: RemotePrincipal
    ) -> tuple[Response | None, str | None]:
        """Send step-up challenges before SDK validation and classify enabled tools."""
        if scope["method"] != "POST":
            return Response(status_code=405, headers={"Allow": "POST"}), None

        if headers.getlist("mcp-protocol-version") != [_PROTOCOL_VERSION]:
            return Response(status_code=400), None

        try:
            payload = decode_security_json(body)

        except (ValueError, RecursionError):
            payload = None

        if not isinstance(payload, dict):
            return Response(status_code=400), None

        params = payload.get("params")
        name = params.get("name") if isinstance(params, dict) else None

        if payload.get("method") == "tools/call" and isinstance(name, str):
            required = self.scopes.get(name)

            if required is not None:
                if required not in principal.scopes:
                    return self._reject(403, "insufficient_scope", required), None

                return None, name

        return None, None

    async def _send_bounded_reply(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        """Check the final stateless JSON reply before committing its headers."""
        start: Message | None = None
        chunks: list[bytes] = []
        size = 0

        async def collect(message: Message) -> None:
            """Retain only the response chunks inside the wire budget."""
            nonlocal start, size

            if message["type"] == "http.response.start":
                start = message

            elif message["type"] == "http.response.body" and size <= MAX_RESPONSE_BYTES:
                chunk = message.get("body", b"")
                size += len(chunk)

                if size > MAX_RESPONSE_BYTES:
                    chunks.clear()

                elif chunk:
                    chunks.append(chunk)

        await self.app(scope, receive, collect)
        if size > MAX_RESPONSE_BYTES:
            await JSONResponse({"error": "payload_too_large"}, status_code=500)(
                scope, receive, send
            )

        elif start is not None:
            await send(start)
            await send({"type": "http.response.body", "body": b"".join(chunks)})

    @staticmethod
    def _without_credentials(scope: Scope) -> Scope:
        """Keep transport secrets outside the SDK and domain handlers."""
        return {
            **scope,
            "headers": [
                (key, value)
                for key, value in scope["headers"]
                if key not in {b"authorization", b"cookie", b"proxy-authorization"}
            ],
        }


def create_remote_app(
    host: MCPHost,
    config: RemoteOAuthConfig,
    *,
    enabled_tools: Collection[str] = DEFAULT_TOOLS,
) -> Starlette:
    """Build the optional ASGI resource server for one shared camera host.

    Run ASGI lifespan once on asyncio. It owns the HTTP client, the MCP host
    and the SDK session manager. The operator supplies the HTTPS proxy and
    the upstream bind. The factory does not open a listener.
    """
    require_sdk_version()
    scopes = tool_scopes(enabled_tools)
    url = TypeAdapter(AnyHttpUrl, config=ConfigDict(url_preserve_empty_path=True))
    issuer_url = url.validate_python(config.issuer_uri)
    resource_url = url.validate_python(config.resource_uri)

    if str(issuer_url) != config.issuer_uri or str(resource_url) != config.resource_uri:
        raise ValueError("MCP issuer and resource URIs must match published metadata")

    # TODO: Integrate the approved issuer and verify discovery, login and
    # credential rotation with the deployment client before exposing a listener.

    metadata_url = build_resource_metadata_url(resource_url)
    admission = RemoteAdmission()
    server = create_camera_server(
        host, enabled_tools=scopes, grants=(), remote_request=_remote_request
    )
    manager = StreamableHTTPSessionManager(
        server,
        stateless=True,
        json_response=True,
        security_settings=TransportSecuritySettings(
            allowed_hosts=[urlsplit(config.resource_uri).netloc],
            allowed_origins=list(config.allowed_origins),
        ),
        max_request_body_size=MAX_BODY_BYTES,
    )

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        """Start host and transport after validating the OAuth configuration."""
        async with (
            httpx2.AsyncClient(
                timeout=2.0,
                trust_env=False,
                limits=httpx2.Limits(max_connections=8, max_keepalive_connections=4),
            ) as client,
            host,
            manager.run(),
            anyio.create_task_group() as maintenance,
        ):
            app.state.introspector = TokenIntrospector(config, client)
            maintenance.start_soon(admission.sweep_idle)

            try:
                yield

            finally:
                maintenance.cancel_scope.cancel()
                app.state.introspector = None

    app = Starlette(
        routes=[
            Route(urlsplit(config.resource_uri).path, StreamableHTTPASGIApp(manager)),
            *create_protected_resource_routes(
                resource_url,
                [issuer_url],
                scopes_supported=(
                    [OBSERVER_SCOPE] if OBSERVER_SCOPE in scopes.values() else None
                ),
            ),
        ],
        lifespan=lifespan,
    )
    app.add_middleware(
        _RemoteAccess,
        config=config,
        scopes=scopes,
        metadata_url=metadata_url,
        admission=admission,
    )
    return app
