# MCP ADR — Local MCP SDK and transport

**Status** Accepted for v0.9.0. The packaged profile passed on the
[tested Jetson configuration](../mcp/jetson-validation.md).

## Release profile

| Concern | Decision |
| --- | --- |
| SDK | Pin the optional MCP runtime to `mcp==2.3.0`. The SDK requires `mcp-types==2.3.0` transitively. |
| Python | Toolkit support is Python 3.10–3.12. The SDK and its types package both require Python 3.10 or later. The validated Jetson runtime uses the JetPack system Python 3.10.12 with access to system packages. |
| Protocol | Target `2026-07-28`. Use `server/discover` to verify capabilities and carry protocol version and client capabilities in each request's `_meta`. |
| Local transport | The client launches one application subprocess with an absolute executable path, fixed argument vector, minimal environment and private stdio pipes. The launcher supplies grants under the [local access policy](ADR-mcp-threat-model-and-access-policy.md#local-profile). There is no local MCP HTTP listener. |
| Hosting | Run the SDK in the camera-owning application's Python process. The application owns capture and optional producers; the injected MCP adapters borrow those sources. |

The SDK v2 API supports discovery, per-request metadata, explicit tool results
and stdio cancellation using the selected interpreter range. The exact pin
bounds the tested SDK API, types and wire behavior. The lockfile bounds the
resolver output for transitive dependencies on supported targets. The toolkit
ships this runtime in its optional `mcp` extra.
SDK 1.30.0 remains the spike's maintenance-line comparison. Before changing
the pin, review upstream release notes, support policy, dependencies and
advisories. Regenerate the relevant locks and rerun the SDK-free core checks,
the protocol matrix and the Jetson gate with the proposed pin. Recheck
cancellation, typed errors, result encoding and cleanup before widening any
support claim.
[SDK v2.3.0 release](https://github.com/modelcontextprotocol/python-sdk/releases/tag/v2.3.0) ·
[SDK package metadata](https://pypi.org/project/mcp/2.3.0/) ·
[Types package metadata](https://pypi.org/project/mcp-types/2.3.0/) ·
[Protocol versioning](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning)

## Hosting and lifecycle

The launch target is an application entry point. The installed
`imx-camera mcp` command owns one CPU camera. Application-owned capture uses
the public `imx_camera_toolkit.mcp.serve_local_stdio` entry. The client
owns the child process and closes its stdin to request graceful shutdown.
The entry validates the local runtime and claims the private pipes before
entering the application lifespan. The lifespan starts its sources before
serving requests. Shutdown stops dispatch and
releases MCP waits before the application closes its owned producers and
camera. For borrowed sources, the MCP host only closes its own resources.
Relaunch starts a fresh process and rediscovers tools. An application with a
physical sensor gives that sensor one owner. Starting a second subprocess
against the same sensor is outside this profile; multiple in-flight calls on
a single host share its sources.
[Injected lifecycle contract](ADR-mcp-camera-ownership.md)

The subprocess uses private POSIX pipes and a separate stderr stream. Its
transport reserves stdout for UTF-8 JSON-RPC, one message per line, before
entering the host. Ordinary stdout writes go to stderr through process exit,
including native capture diagnostics. The transport closes on EOF, a broken
output pipe, one second of blocked response delivery, an incoming frame over
64 KiB excluding its newline, a duplicate outstanding request ID, or a ninth
outstanding request. An ID remains outstanding until its response is written
or the SDK settles its cancellation. The SDK cancels in-flight dispatch on
disconnect. The host then drains its cooperative snapshot waits before the
camera owner closes capture. The one-second write deadline covers the
transport only. Capture shutdown is governed by its backend.
[Local launch and verification](../mcp/README.md#local-stdio-launch) ·
[stdio binding](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio) ·
[Local scopes and grants](ADR-mcp-threat-model-and-access-policy.md#local-profile)

Loopback Streamable HTTP would let several clients attach to one long-lived
application, including a camera already owned by a web application. It adds
a listener restricted to loopback, per-launch credentials distinct from
field-mode credentials, an exact Host/port allowlist, validation of any
supplied Origin, and network request admission. A native client can connect
without an Origin if it authenticates. An ASGI mount would also need the parent
lifespan to enter the SDK transport manager exactly once and coordinate its
teardown with the camera owner. At `2026-07-28`, HTTP requests are
stateless at the protocol layer. Supporting the earlier HTTP revision adds
initialization and compatible handling of session state. Stdio fits the
trusted local client-launch model and avoids these additional hosting
requirements.
[Streamable HTTP binding](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http) ·
[SDK ASGI mounting example](https://py.sdk.modelcontextprotocol.io/run/asgi/#mounting-it)

## Workstation interoperability evidence

The [fixture probe](../../examples/mcp_runtime_spike/probe_profile.py) uses
real stdio subprocesses and the approved synthetic contract fixtures. It
verifies discovery, `tools/list`, the three camera calls, SDK validation of
structured output, a 619-byte JPEG and matching JSON metadata, a completed
`snapshot_stale` error and a JSON-RPC `-32602` lookup error. The client
cancels after a progress notification and lists tools again after the
server's wait releases. A fresh subprocess serves status after relaunch.
The wire check requests `2099-01-01`, receives `-32022` with the requested
revision and `["2026-07-28"]` in `supported`, then retries discovery on the
same pipe with the supported revision. Closing stdin makes the child exit
cleanly with diagnostics on stderr.

| Client | Server | Revision and outcome |
| --- | --- | --- |
| SDK 2.3.0, auto-discovery | SDK 2.3.0 fixture probe | `2026-07-28`. Full probe passes on macOS ARM64 with CPython 3.10.20, 3.11.13 and 3.12.0. The received JPEG also decoded to a 1×1 PNG with macOS Image I/O. |
| SDK 2.3.0, forced legacy mode | SDK 2.3.0 and SDK 1.30.0 runtime spike | `2025-11-25`. Handshake, list, status and synthetic JPEG pass. Legacy compatibility evidence only. |
| Raw JSON-RPC probe | SDK 2.3.0 fixture probe | Unsupported revision rejected, discovery retry succeeds on `2026-07-28`. |

The Python client exposes typed image blocks and structured metadata.
A client UI needs to handle both blocks to display the image and metadata.
Desktop UI rendering remains a separate compatibility check. The local release
profile requires modern discovery over private POSIX pipes. SDK 2.3.0 can
accept legacy stdio initialization, so dispatch must enforce the same grants
on any request it admits.

Run from the repository root on a workstation. The optional macOS commands
below render the JPEG received by the client to a PNG and report its dimensions.

```bash
spike_dir=examples/mcp_runtime_spike
uv run --project "$spike_dir" --locked --group sdk-v2 \
  python "$spike_dir/probe_profile.py"

render_dir=$(mktemp -d)
uv run --project "$spike_dir" --locked --group sdk-v2 \
  python "$spike_dir/probe_profile.py" --jpeg-output "$render_dir/received.jpg"
sips -s format png "$render_dir/received.jpg" --out "$render_dir/received.png"
sips -g pixelWidth -g pixelHeight "$render_dir/received.png"
```

### Synthetic camera host results

These results use the production camera tool factory and stdio transport with
a synthetic source on macOS ARM64. Each stdio launch has one connection.
The overlap test sends concurrent requests over that connection and verifies
one capture startup, shared snapshot admission, and cleanup before one stop.
The relaunch test opens a fresh process after EOF.

| Client | Environment | Revision and outcome |
| --- | --- | --- |
| Python SDK 2.3.0 and raw JSON-RPC assertions | CPython 3.10.20, 3.11.13, 3.12.0 | `2026-07-28`. All 14 host protocol cases pass. They cover discovery, policy, all three calls, malformed parameters, JPEG freshness and limits, deadline, cancellation, EOF, relaunch and unsupported revision. |
| Go SDK 1.8.0 | Go 1.26.11, CPython 3.10.20, 3.11.13, 3.12.0, Python SDK 2.3.0 | `2026-07-28`. Discovery, listing and all three calls pass. Go's JPEG decoder returns a 1×1 image, and the JSON text and structured metadata match. |
| TypeScript SDK 2.4.0, built-in stdio transport | Node.js 26.7.0, CPython 3.10.20 | Discovery closes before negotiation. The launcher supplies socket descriptors on this host, and the server requires POSIX pipes. |

Run the [Go probe](../../tests/integration/mcp_go_client.go) on a workstation
with Go 1.25 or newer. The probe runs from a temporary module and uses the
project's Python test environment for the synthetic server.
[Go SDK release](https://github.com/modelcontextprotocol/go-sdk/releases/tag/v1.8.0)

```bash
uv sync --frozen --extra preview --extra mcp --group dev
project_dir="$PWD"
probe_dir=$(mktemp -d)
cp tests/integration/mcp_go_client.go "$probe_dir/"
(
  cd "$probe_dir"
  go mod init imx-mcp-probe
  go get github.com/modelcontextprotocol/go-sdk/mcp@v1.8.0
  go run . "$project_dir/.venv/bin/python" \
    "$project_dir/tests/integration/test_mcp_camera_tools.py"
)
```

## Application inference serialization

For v0.9.0 the camera-owning process may supply one explicitly versioned
model-neutral projection of a cached inference result. Use one dedicated mapper
thread per configured host, one active mapping and zero queued calls. The
250 ms deadline bounds the request wait. Timeout and disconnect leave admission
occupied until work completes. Shutdown drains the mapper before releasing
owned resources, so the application must supply a finite, independent callback.

Cap the detached application JSON at 16 KiB and reject invalid or oversized
payloads atomically. Compute the payload budget before SDK wrapping. Verify
freshness and provenance before SDK exposure. Measure the local budget on
Jetson and enforce remote admission and response limits before enabling remote access.
[Application inference payload contract](../mcp/README.md#application-inference-payloads)

## Remote profile follow-up

Select the deployed client/SDK/revision matrix and recheck the standards
before implementing remote Streamable HTTP. Verify POST
handling, Accept negotiation, request metadata headers and header/body
agreement, modern errors and HTTP status mapping, SSE proxy buffering,
disconnect cancellation and retry semantics. Modern HTTP has no standalone
GET SSE stream or protocol session ID. If a separate legacy profile is
approved, verify its handshake and session, GET/DELETE and resumption
behavior under that revision. Check actual client limits against the
snapshot envelope. Enter the transport lifecycle from the parent ASGI
lifespan if mounted into the camera application.

Apply the remote access policy for TLS, proxies, exact Host and Origin checks, and OAuth
resource-server requirements. Recheck protected resource metadata and
challenge behavior, audience and scope on every protected request, and
non-shared caching for principal-specific results. Complete the remote
release gates before enabling the profile.
[Remote access policy](ADR-mcp-threat-model-and-access-policy.md#remote-profile) ·
[MCP HTTP authorization](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) ·
[Release checklist](../RELEASE_CHECKLIST.md#mcp-release-gates)
