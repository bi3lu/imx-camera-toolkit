"""Compose the authenticated, stateless MCP resource server."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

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
from mcp.server.transport_security import (
    RequestBodyLimitMiddleware,
    TransportSecuritySettings,
)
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
from .sdk_server import DEFAULT_TOOLS, OBSERVER_SCOPE, create_camera_server, tool_scopes

_PROTOCOL_VERSION = "2026-07-28"
_MAX_BODY_BYTES = 64 * 1024
_PRINCIPAL_KEY = "imx_mcp_principal"


def _request_grants(context: ServerRequestContext[object]) -> Collection[str]:
    """Use only the principal assigned by HTTP ingress for this request."""
    request = context.request

    if isinstance(request, Request):
        principal = request.scope.get(_PRINCIPAL_KEY)

        if (
            isinstance(principal, RemotePrincipal)
            and time.time() < principal.expires_at
        ):
            return principal.scopes

    return ()


class _RemoteAccess:
    """Check the HTTP boundary before forwarding requests to the SDK."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        config: RemoteOAuthConfig,
        scopes: dict[str, str],
        metadata_url: AnyHttpUrl,
    ) -> None:
        """Bind immutable resource policy and install the pre-decode limit."""
        uri = urlsplit(config.resource_uri)
        self.app = app
        self.resource_path = uri.path
        self.metadata_path = urlsplit(str(metadata_url)).path
        self.host = uri.netloc
        self.origins = frozenset(config.allowed_origins)
        self.scopes = scopes
        self.metadata_url = str(metadata_url)
        self.check_body = RequestBodyLimitMiddleware(
            self._authorize_tool, _MAX_BODY_BYTES
        )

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
        """Authenticate protected requests before decoding any tool message."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def no_store(message: Message) -> None:
            """Keep principal-specific replies and denials out of caches."""
            if message["type"] == "http.response.start":
                headers = [
                    (key, value)
                    for key, value in message.get("headers", [])
                    if key.lower() != b"cache-control"
                ]
                message["headers"] = headers + [(b"cache-control", b"no-store")]

            await send(message)

        headers = Headers(scope=scope)
        origins = headers.getlist("origin")
        path = scope["path"]

        if headers.getlist("host") != [self.host]:
            response = Response(status_code=421)

        elif origins and (len(origins) != 1 or origins[0] not in self.origins):
            response = Response(status_code=403)

        elif path == self.metadata_path:
            # Discovery is public. Keep any incoming credentials outside it:
            await self.app(self._without_credentials(scope), receive, send)
            return

        elif path != self.resource_path:
            response = Response(status_code=404)

        elif scope["query_string"]:
            response = self._reject(400, "invalid_request")

        else:
            await self._authenticate(scope, headers, receive, no_store)
            return

        await response(scope, receive, no_store)

    async def _authenticate(
        self, scope: Scope, headers: Headers, receive: Receive, send: Send
    ) -> None:
        """Exchange a single Bearer field and attach only verified identity."""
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
            introspector = getattr(scope["app"].state, "introspector", None)

            if isinstance(introspector, TokenIntrospector):
                try:
                    principal = await introspector.verify(token)

                except IssuerUnavailable:
                    await Response(status_code=503)(scope, receive, send)
                    return

                if principal is not None:
                    request_scope = self._without_credentials(scope)
                    request_scope[_PRINCIPAL_KEY] = principal
                    await self._route_authenticated(
                        request_scope, headers, receive, send
                    )
                    return

                response = self._reject(401, "invalid_token", initial)

            else:
                response = Response(status_code=503)

        await response(scope, receive, send)

    async def _route_authenticated(
        self, scope: Scope, headers: Headers, receive: Receive, send: Send
    ) -> None:
        """Route only the current POST binding to the camera tool server."""
        if scope["method"] != "POST":
            await Response(status_code=405, headers={"Allow": "POST"})(
                scope, receive, send
            )

        elif headers.getlist("mcp-protocol-version") != [_PROTOCOL_VERSION]:
            await Response(status_code=400)(scope, receive, send)

        else:
            await self.check_body(scope, receive, send)

    async def _authorize_tool(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Send HTTP step-up challenges before SDK tool validation and dispatch."""
        message = await receive()

        if message["type"] == "http.disconnect" or message.get("more_body", False):
            return

        try:
            payload = decode_security_json(message.get("body", b""))

        except (ValueError, RecursionError):
            payload = None

        if not isinstance(payload, dict):
            await Response(status_code=400)(scope, receive, send)
            return

        params = payload.get("params")
        name = params.get("name") if isinstance(params, dict) else None
        required = (
            self.scopes.get(name)
            if payload.get("method") == "tools/call" and isinstance(name, str)
            else None
        )
        principal: RemotePrincipal = scope[_PRINCIPAL_KEY]

        if time.time() >= principal.expires_at:
            await self._reject(401, "invalid_token")(scope, receive, send)
            return

        if required is not None and required not in principal.scopes:
            await self._reject(403, "insufficient_scope", required)(
                scope, receive, send
            )
            return

        pending = True

        async def replay() -> Message:
            """Replay the identical body once and preserve disconnect messages."""
            nonlocal pending

            if pending:
                pending = False
                return message

            return await receive()

        await self.app(scope, replay, send)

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
    server = create_camera_server(
        host, enabled_tools=scopes, grants=(), request_grants=_request_grants
    )
    manager = StreamableHTTPSessionManager(
        server,
        stateless=True,
        json_response=True,
        security_settings=TransportSecuritySettings(
            allowed_hosts=[urlsplit(config.resource_uri).netloc],
            allowed_origins=list(config.allowed_origins),
        ),
        max_request_body_size=_MAX_BODY_BYTES,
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
        ):
            app.state.introspector = TokenIntrospector(config, client)

            try:
                yield

            finally:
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
        _RemoteAccess, config=config, scopes=scopes, metadata_url=metadata_url
    )
    return app
