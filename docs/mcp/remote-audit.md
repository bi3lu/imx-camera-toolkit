# Remote MCP audit and telemetry

The experimental remote ASGI app builds one terminal audit event per HTTP request,
including public discovery, early denials and disconnects. The app generates
an opaque UUIDv4 and returns it in `X-Request-ID` when it can send a response.
Use that header to look up the event. The JSON-RPC ID still belongs to the
client protocol. Caller-supplied correlation headers and JSON-RPC IDs are
excluded from audit records.

## Record and metrics

| Field | Meaning |
| --- | --- |
| `request_id`, `timestamp_unix_ns`, `duration_ms` | Server-generated correlation ID, wall-clock completion time and elapsed time from a monotonic clock. |
| `operation`, `tool` | Fixed operation category and a configured tool name if identified after authentication and subject admission. Unrecognized or uninspected names produce a null tool. |
| `principal` | Pseudonym derived by keyed HMAC from the verified issuer and subject. Null before verification. Token and client ID changes preserve the pseudonym within an app instance. A new app instance uses a new random key. |
| `stage`, `outcome` | Fixed request stage and terminal outcome. Outcomes cover completion, denial, invalid input, limits, timeout, cancellation and failure. SDK tool errors can appear in HTTP 200 responses. |
| `event`, `control_fields`, `control_revision` | Request or control audit event. A control intent lists requested fields permitted by the application. A successful control result includes allowlisted changed field names and the committed revision. |

An operator can read `app.state.telemetry.snapshot()` from the serving asyncio
loop. It exposes counts and duration sums and buckets by operation, configured
tool and outcome. Bucket counts are disjoint, with a final overflow bucket.
Request IDs, principals and client input are excluded from metric labels.
There is no metrics route or automatic export. All requests update the fixed
series. Only ingress-limit records are sampled under excess load, up to 128
per monotonic second. Requests that pass ingress retain their own audit events.
Monitor `dropped_events` and `sink_failures` alongside the snapshot.

## Local handling and deployment

Configure the Python logger `imx_camera_toolkit.mcp.audit` at INFO with a
local handler that emits only the JSON message. Set `propagate` to false
for that logger when it has a dedicated handler. Protect read access, configure
a short finite retention period with automatic expiry, and cover rotated logs
and backups in deletion. Configure bounded storage and sink operations, and
monitor the local logging service for failures. Request handling continues
when its ordinary diagnostic logger raises. No request events are queued by
the toolkit.

Use an explicit logging allowlist for the deployed Python process and proxy.
The resource server suppresses records from loaded SDK, transport and toolkit
loggers during remote requests and disables the remote SDK's default request
tracing middleware. The deployment still controls server logging outside
ASGI, logging from background workers, app callbacks, and agent or proxy
instrumentation. Disable generic access logs and raw error/trace export on
the MCP listener. In a dedicated Python process, route only the audit logger
to the audit destination and disable logging handler tracebacks
(`logging.raiseExceptions = False`). Configure health monitoring and sink
failure reporting with fixed counters or messages.

If proxy access logging is required, use numeric status, duration, and the
validated server-generated response ID. Use an empty correlation field for
requests that never received a backend response. Avoid generic request-line
log formats and any inbound-supplied IDs. Exclude URLs and query strings,
headers, request bodies, responses, raw exceptions, private paths, prompts,
media, and model data from logs and traces. Use the same restriction for issuer
client instrumentation and ensure the issuer has its own credential-handling
policy. Verify this policy on the chosen proxy and collector before remote
deployment.

## Control audit contract

An embedded application enabling [live controls](README.md#remote-live-camera-controls)
supplies a local sink through `control_audit_sink`. The authorized SDK handler
records intent and outcome on the control worker. The synchronous sink acknowledges a durable
record by returning or raises on failure. The controller callback validates
and applies its transition atomically. The sink and controller must bound
blocking time, and the sink must support its configured retention policy.

The helper requires a recorded `control_intent` before invoking the controller.
A missing sink or failed intent returns the sanitized internal tool error and
leaves the controller untouched. The result shares the request ID and reports
the committed revision and allowed field names on success, or a failure without
a revision. If the result cannot be recorded, the helper preserves any already
committed transition, counts the sink failure and blocks further writes for
that app instance. Investigate unmatched intent records, reconcile the
controller state and restore the sink before restarting the app to resume
writes. Control values and previous settings are excluded from both records.

## Verification

On a workstation, exercise the SDK with a synthetic issuer and local test
sources after installing the locked MCP extra.

```bash
uv run --frozen --extra preview --extra mcp --group dev pytest \
  tests/unit/test_mcp_telemetry.py tests/integration/test_mcp_remote_auth.py --no-cov
```

Before remote release, capture the deployed backend, proxy and collector logs
with synthetic markers for credentials, query strings, media, model values,
and exceptions. Verify that only allowed fields reach storage. Check correlation
on denials and failures, retention expiry and sink failure handling, and repeat
under the [Jetson admission trial](jetson-inference-validation.md#remote-http-admission-trial).
