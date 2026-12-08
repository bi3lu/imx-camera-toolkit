"""Verify the deployed TLS edge using short-lived credentials from private files."""

import argparse
import http.client
import json
import re
import ssl
from pathlib import Path
from urllib.parse import urlsplit


def main() -> None:
    """Check discovery, origin, authorization and recovery after an aborted upload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource", required=True)
    parser.add_argument("--issuer", required=True)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--ca", type=Path)
    parser.add_argument("--observer-token", required=True, type=Path)
    parser.add_argument("--unscoped-token", required=True, type=Path)
    args = parser.parse_args()
    uri = urlsplit(args.resource)
    if (
        uri.scheme != "https"
        or uri.path != "/mcp"
        or uri.query
        or uri.fragment
        or not uri.hostname
        or uri.username is not None
    ):
        parser.error("resource must be https://authority/mcp")
    tls = ssl.create_default_context(cafile=args.ca)
    metadata = "/.well-known/oauth-protected-resource/mcp"
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "MCP-Protocol-Version": "2026-07-28",
        "MCP-Method": "tools/call",
        "MCP-Name": "camera_status",
        "Origin": args.origin,
    }
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "camera_status",
                "arguments": {},
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    "io.modelcontextprotocol/clientCapabilities": {},
                },
            },
        }
    )

    def check(
        method: str, path: str, status: int, extra: dict[str, str]
    ) -> tuple[http.client.HTTPMessage, bytes]:
        conn = http.client.HTTPSConnection(uri.netloc, context=tls, timeout=8)

        try:
            conn.request(
                method, path, body if method == "POST" else None, headers | extra
            )
            response = conn.getresponse()

            if response.status != status:
                raise RuntimeError(
                    f"{method} expected {status}, received {response.status}"
                )

            return response.headers, response.read()

        finally:
            conn.close()

    _, data = check("GET", metadata, 200, {})
    discovery = json.loads(data)

    if (
        discovery["resource"] != args.resource
        or args.issuer not in discovery["authorization_servers"]
    ):
        raise RuntimeError("Discovery mismatch")

    check("GET", metadata, 421, {"Host": "invalid.example"})
    check("GET", metadata, 403, {"Origin": "https://invalid.example"})
    check("GET", metadata + "?probe=1", 400, {})
    reply, _ = check("OPTIONS", "/mcp", 204, {"Access-Control-Request-Method": "POST"})

    if reply.get("Access-Control-Allow-Origin") != args.origin:
        raise RuntimeError("Preflight origin mismatch")

    challenge, _ = check("POST", "/mcp", 401, {})

    if f'resource_metadata="https://{uri.netloc}{metadata}"' not in challenge.get(
        "WWW-Authenticate", ""
    ):
        raise RuntimeError("Missing discovery challenge")

    check("POST", "/mcp", 401, {"Authorization": "Bearer synthetic-invalid"})

    def bearer(path: Path) -> dict[str, str]:
        token = path.read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", token):
            raise ValueError("Invalid bearer file format")
        return {"Authorization": f"Bearer {token}"}

    check("POST", "/mcp", 403, bearer(args.unscoped_token))
    partial_headers = headers | bearer(args.observer_token) | {"Content-Length": "256"}
    conn = http.client.HTTPSConnection(uri.netloc, context=tls, timeout=8)

    try:
        conn.request("POST", "/mcp", b"{", partial_headers)

        if conn.getresponse().status != 408:
            raise RuntimeError(
                "Slow authenticated upload did not reach the backend deadline"
            )

    finally:
        conn.close()

    conn = http.client.HTTPSConnection(uri.netloc, context=tls, timeout=8)

    try:
        conn.request("POST", "/mcp", b"{", partial_headers)

    finally:
        conn.close()

    reply, data = check("POST", "/mcp", 200, bearer(args.observer_token))

    if not reply.get("X-Request-ID") or json.loads(data)["result"]["isError"]:
        raise RuntimeError("Scoped camera_status failed")

    print(
        "TLS discovery, preflight, denials, disconnect and scoped camera_status passed."
    )


if __name__ == "__main__":
    main()
