"""Validate remote MCP identity through one configured OAuth issuer."""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote_plus, urlsplit

import httpx2

_ISSUER_DEADLINE = 2.0
_MAX_INTROSPECTION_BYTES = 16 * 1024
_MAX_TOKEN_BYTES = 8 * 1024
_HTTPS_URI = re.compile(
    r"https://[a-z0-9.-]+(?::[1-9][0-9]{0,4})?(?:/[A-Za-z0-9._~/-]*)?"
)
_BEARER_TOKEN = re.compile(r"[A-Za-z0-9._~+/-]+=*")
_SCOPE = re.compile(r"[\x21\x23-\x5b\x5d-\x7e]+")
_IDENTITY = re.compile(r"[\x21-\x7e]{1,255}")


def _validate_uri(value: str, *, require_path: bool = False) -> None:
    """Require a canonical HTTPS URI safe to publish in a challenge."""
    if type(value) is not str or len(value) > 2048 or not _HTTPS_URI.fullmatch(value):
        raise ValueError("MCP OAuth endpoints must use canonical HTTPS URIs")

    uri = urlsplit(value)

    if uri.port == 443 or any(p in {".", ".."} for p in uri.path.split("/")):
        raise ValueError("MCP OAuth endpoints must use canonical HTTPS URIs")

    hostname = uri.hostname or ""

    if not all(
        re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
        for label in hostname.split(".")
    ):
        raise ValueError("MCP OAuth endpoints require a valid hostname")

    if require_path and (not uri.path or uri.path.endswith("/") or "//" in uri.path):
        raise ValueError("MCP OAuth endpoint requires an explicit canonical path")


@dataclass(frozen=True, slots=True)
class RemoteOAuthConfig:
    """Bind one HTTPS MCP resource to its trusted introspection endpoint."""

    resource_uri: str
    issuer_uri: str
    introspection_uri: str
    client_id: str
    client_secret: str = field(repr=False)
    allowed_origins: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate application configuration before the host starts."""
        _validate_uri(self.resource_uri, require_path=True)
        _validate_uri(self.issuer_uri)
        _validate_uri(self.introspection_uri, require_path=True)

        if urlsplit(self.issuer_uri).netloc != urlsplit(self.introspection_uri).netloc:
            raise ValueError(
                "MCP OAuth introspection must use the configured issuer origin"
            )

        if urlsplit(self.resource_uri).path.startswith("/.well-known/"):
            raise ValueError(
                "MCP resource path must be outside the well-known namespace"
            )

        if type(self.allowed_origins) is not tuple:
            raise ValueError("MCP allowed origins must be a tuple")

        for origin in self.allowed_origins:
            _validate_uri(origin)

            if urlsplit(origin).path:
                raise ValueError(
                    "MCP allowed origins must contain only scheme and authority"
                )

        if not all(
            type(value) is str and _IDENTITY.fullmatch(value)
            for value in (self.client_id, self.client_secret)
        ):
            raise ValueError(
                "MCP OAuth introspection requires explicit client credentials"
            )


@dataclass(frozen=True, slots=True)
class RemotePrincipal:
    """Identity and grants from the current request's verified access token."""

    issuer: str
    subject: str
    client_id: str
    scopes: frozenset[str]
    expires_at: int


class IssuerUnavailable(Exception):
    """The configured issuer did not provide a usable introspection response."""


def valid_bearer_token(token: str) -> bool:
    """Check the size and RFC 6750 syntax of a bearer credential."""
    return len(token) <= _MAX_TOKEN_BYTES and _BEARER_TOKEN.fullmatch(token) is not None


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous duplicate fields in security-relevant JSON."""
    result: dict[str, Any] = {}

    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")

        result[key] = value

    return result


def _reject_constant(_: str) -> None:
    """Reject non-JSON numeric constants."""
    raise ValueError("invalid JSON constant")


def decode_security_json(body: bytes) -> object:
    """Decode one UTF-8 JSON value with unambiguous object fields."""
    return json.loads(
        body.decode("utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )


class TokenIntrospector:
    """Verify a bearer on each request without caching or returning credentials."""

    def __init__(self, config: RemoteOAuthConfig, client: httpx2.AsyncClient) -> None:
        """Borrow an async client from the remote application's lifespan."""
        self._config = config
        self._client = client
        self._auth = httpx2.BasicAuth(
            quote_plus(config.client_id), quote_plus(config.client_secret)
        )

    async def verify(self, token: str) -> RemotePrincipal | None:
        """Return an active principal or reject an unusable credential.

        Raises:
            IssuerUnavailable: If the configured endpoint cannot answer reliably.
        """
        try:
            claims = await asyncio.wait_for(self._introspect(token), _ISSUER_DEADLINE)

        except (httpx2.HTTPError, ValueError, RecursionError, asyncio.TimeoutError):
            raise IssuerUnavailable from None

        if not isinstance(claims, dict) or type(claims.get("active")) is not bool:
            raise IssuerUnavailable

        if not claims["active"]:
            return None

        issuer, subject, client_id = (
            claims.get(name) for name in ("iss", "sub", "client_id")
        )
        audience = claims.get("aud")
        token_type = claims.get("token_type")

        if (
            issuer != self._config.issuer_uri
            or not isinstance(subject, str)
            or not _IDENTITY.fullmatch(subject)
            or not isinstance(client_id, str)
            or not _IDENTITY.fullmatch(client_id)
            or not (
                audience == self._config.resource_uri
                or audience == [self._config.resource_uri]
            )
            or not isinstance(token_type, str)
            or token_type.lower() != "bearer"
        ):
            return None

        now = time.time()
        expires_at = claims.get("exp")
        issued_at = claims.get("iat")
        not_before = claims.get("nbf", issued_at)

        if (
            type(expires_at) is not int
            or type(issued_at) is not int
            or type(not_before) is not int
            or not 0 <= issued_at <= now < expires_at
            or not 0 <= not_before <= now
        ):
            return None

        scope = claims.get("scope", "")

        if not isinstance(scope, str) or len(scope) > 2048:
            return None

        scopes = scope.split(" ") if scope else []

        if any(not _SCOPE.fullmatch(value) for value in scopes):
            return None

        return RemotePrincipal(
            self._config.issuer_uri, subject, client_id, frozenset(scopes), expires_at
        )

    async def _introspect(self, token: str) -> object:
        """Exchange the token with the fixed issuer endpoint over TLS."""
        async with self._client.stream(
            "POST",
            self._config.introspection_uri,
            data={"token": token, "token_type_hint": "access_token"},
            auth=self._auth,
            headers={"Accept": "application/json", "Accept-Encoding": "identity"},
            follow_redirects=False,
        ) as response:
            if (
                response.status_code != 200
                or response.headers.get("content-type", "")
                .split(";", 1)[0]
                .strip()
                .lower()
                != "application/json"
                or response.headers.get("content-encoding", "identity").lower()
                != "identity"
            ):
                raise IssuerUnavailable

            body = bytearray()

            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > _MAX_INTROSPECTION_BYTES:
                    raise IssuerUnavailable

                body.extend(chunk)

        return decode_security_json(bytes(body))
