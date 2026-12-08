# MCP ADR — Remote OAuth resource server

**Status** Experimental foundation. Deployment issuer and client approval is pending.

## Profile

The remote resource server uses the optional MCP Python SDK 2.3.0 and the
2026-07-28 stateless Streamable HTTP binding. The application binds one
shared camera host. The internal ASGI factory requires explicit OAuth
configuration and is outside the default launcher. The local stdio profile
and browser field-mode authentication use their existing entry points and
grants.
[Local SDK and transport](ADR-mcp-local-sdk-and-transport.md) ·
[MCP authorization](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) ·
[Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)

| Boundary | Contract |
| --- | --- |
| Client to resource server | One canonical HTTPS URI with an explicit path, such as `https://camera.example/mcp`. Authenticate each request with an OAuth bearer in the Authorization header. |
| Resource discovery | The resource server publishes RFC 9728 metadata at `/.well-known/oauth-protected-resource/mcp` for that example. The URL in the challenge, the published resource and the audience derive from the same configuration. |
| Client to issuer | The issuer publishes its authorization-server metadata, registers clients and implements authorization code with PKCE and RFC 8707 resource indicators. The operator approves the issuer and client registration method. |
| Resource server to issuer | One configured HTTPS introspection endpoint on the issuer origin. The resource server authenticates with confidential client credentials via HTTP Basic over TLS. It uses a bounded request deadline and response size, without following redirects or environment proxy settings. |
| Proxy to resource server | The proxy supplies the configured Host and restricts the upstream to a private listener. The app checks Host and any supplied Origin against exact values. Deployment owns TLS, access restrictions and proxy logging. |
| Transport to tool dispatch | The server passes the verified issuer, subject, client ID, expiry and grants in request-local state. Camera and inference handlers receive no bearer. |

[RFC 9728 Protected Resource Metadata](https://www.rfc-editor.org/rfc/rfc9728) ·
[RFC 8707 Resource Indicators](https://www.rfc-editor.org/rfc/rfc8707) ·
[RFC 7662 Token Introspection](https://www.rfc-editor.org/rfc/rfc7662)

## Validation and scope decisions

The issuer determines whether an access token is authentic and active. An
active response must identify a bearer access token and include the exact
configured issuer, the MCP URI as its sole audience, the subject and client
ID, and integer Unix seconds for issuance and expiry. Enforce an optional
not-before claim and parse the issuer's space-delimited OAuth scope string.
No grace period applies. Missing scope grants an empty tool list. The
resource server uses live introspection without a credential cache. Issuer
key rotation and revocation take effect on the next request once the issuer
reports the new state. An issuer outage or unusable response returns HTTP
`503` before any camera operation.

Discovery and dispatch share one enabled-tool grant table. The basic
challenge requests `mcp:camera:status` when an observer tool is enabled.
Snapshot, inference and live controls require their own exact grants. Both listing and
direct calls apply the grants for that request. An HTTP `403` for an enabled
tool includes `insufficient_scope`, the tool's required grant, and the
metadata URI. Missing or invalid bearers receive `401` with the metadata URI.
Repeated authorization fields or a Bearer scheme without a credential receive
`400`. Protected replies use `Cache-Control: no-store`.
[Access matrix](ADR-mcp-threat-model-and-access-policy.md#scope-and-tool-policy) ·
[RFC 6750 Bearer Token Usage](https://www.rfc-editor.org/rfc/rfc6750)

## Request budgets

The remote app applies these provisional limits per ASGI app instance on
a single asyncio event loop. They use the existing snapshot and mapper limits and
the offered rates in the [Jetson benchmark](../mcp/jetson-inference-validation.md).
Confirm the budgets under the actual deployment workload before remote release.

| Boundary | Limit |
| --- | --- |
| HTTP ingress, including public metadata | 60 attempts per second with a burst of 32, and up to 16 admitted requests, checked before body reads or introspection. |
| Protected POST body | 64 KiB even without Content-Length, with a one-second upload deadline. An oversized upload is rejected before introspection or JSON decoding. |
| Verified identity | 15 attempts per second with a burst of 16, two concurrent requests and one concurrent call of each tool. Charge by exact issuer and subject before JSON decoding, across token rotation and client IDs that share the same subject. |
| Identity state | 256 entries. Entries with no active work expire after 60 seconds without attempts. The app removes expired entries on a five-second sweep or when the table fills, and refuses new subjects while capacity is exhausted. |
| Shared dispatch | Eight admitted requests across all subjects, with at most two snapshots, one latest-inference mapping and four calls of each other enabled tool. Admissions do not wait for a free slot. |
| Response body | 768 KiB for the final stateless JSON response, including the protocol envelope. Snapshot handling also keeps its configured wire limit and the inference mapper keeps its 16 KiB application payload limit. |
| Deadlines | Four seconds from the ASGI HTTP entry, including upload, introspection, dispatch and response send. Existing inner limits include two seconds for introspection, at most one second for snapshot handling and up to 250 ms for waiting on the mapper. |

HTTP `429` denotes an ingress rate limit or a subject limit. HTTP `503`
with `Retry-After: 1` denotes shared capacity exhaustion, including a full
identity table. The `429` responses also include `Retry-After: 1`. A slow
upload returns `408`, a large upload returns `413`, and expiring the
overall deadline before response headers returns `504`. If the final JSON
reply exceeds its cap, HTTP `500` carries `{"error":"payload_too_large"}`.
Existing tool errors still report conditions such as `request_timeout`
and snapshot `payload_too_large` in JSON-RPC results.

The subject and shared dispatch slots stay reserved while underlying
snapshot cleanup or executor work remains active, even after an HTTP
disconnect or timeout. A subject cannot take both snapshot slots. An
occupied mapper is shared across subjects, while observer tools retain
their own capacity. Token introspection still runs on every admitted
credentialed request. The deployment proxy owns connection and header
budgets, client isolation before identity is known, body restrictions at
the edge and downstream send timeouts. These app budgets cover the MCP
listener. Browser preview streams use their own delivery path.

## Audit and telemetry

The app correlates HTTP responses and audit events with a server-generated
`X-Request-ID`. It counts outcomes with fixed metric labels and records
verified subjects as app-local pseudonyms. The deployment configures an
allowlisted local audit logger and retention policy, and verifies that the
proxy and collector exclude sensitive data.
[Remote MCP audit and telemetry](../mcp/remote-audit.md)

## Verification

The workstation test uses the pinned Python SDK client over an in-process
ASGI transport with an isolated introspection fixture. It exercises protected
resource discovery, authenticated list and call, denied camera reads,
invalid token claims, wrong Host and Origin, credential revocation and
replacement, and issuer failures. It also exercises oversized and slow
uploads, the final response cap, rate recovery, two-subject admission,
and capacity retention during snapshot cleanup and mapper execution.

```bash
uv run --frozen --extra mcp --extra preview --group dev \
  pytest tests/integration/test_mcp_remote_auth.py --no-cov
```

Before deployment, record the chosen issuer or gateway, client version and
registration, canonical resource URI, and introspection claim compatibility.
Verify client login, scope step-up and issuer rotation over TLS in the target
environment. Record matched device evidence for normal and overloaded HTTP
traffic, including access for a second subject and recovery after pressure.
[Remote Jetson trial](../mcp/jetson-inference-validation.md#remote-http-admission-trial) ·
[Release checklist](../RELEASE_CHECKLIST.md#mcp-release-gates)
