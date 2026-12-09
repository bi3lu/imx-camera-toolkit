# Remote MCP security review

**Decision for v0.9.0, 9 December 2026 — keep remote exposure disabled.** The
workstation checks below cover the observer service and selected opt-in tools.
The release maintainer can approve a specific deployment once the open gates
have closure evidence for its release candidate and all P0/P1 findings are closed.

Reviewed [runtime revision 3305ff8](https://github.com/bi3lu/imx-camera-toolkit/commit/3305ff85b38b26bbe548b31710cf19322aaeb994)
on macOS 27.2.1, CPython 3.11.13, MCP SDK 2.3.0. The review added a test for
scope withdrawal on an active bearer. The runtime under test matches that revision.

## Data flows and evidence

The [threat matrix](../adr/ADR-mcp-threat-model-and-access-policy.md#threats-and-acceptance-evidence)
defines the access policy. The [Caddy configuration](../../deploy/mcp/Caddyfile)
forwards public OAuth resource metadata and the protected `/mcp` route over a
Unix socket. The [service factory](../../imx_camera_toolkit/_internal/mcp/deployment.py)
owns one CPU camera and enables only `camera_status` and `camera_capabilities`.
Snapshot, inference status/results and live controls require application opt-in.
The separate preview service authenticates its own browser session.

| Boundary | Enforcement | Workstation evidence |
| --- | --- | --- |
| HTTPS ingress to camera service | Exact Host and configured browser Origin, header-only bearer, resource query rejected. Caddy strips forwarding headers. | [Remote integration tests](../../tests/integration/test_mcp_remote_auth.py), especially `test_remote_boundary_and_issuer_failure`. The [earlier TLS trial](../MCP_SECURITY.md#evidence-and-release-gate) also exercised Caddy and its Unix upstream. |
| Bearer and introspection secret to issuer | [Introspector](../../imx_camera_toolkit/_internal/mcp/remote_auth.py) posts only to the configured same-issuer HTTPS endpoint. Redirects are disabled. The [remote app](../../imx_camera_toolkit/_internal/mcp/remote_app.py) disables environment proxies. | The fixture checks the destination for each request. Redirection and issuer failures return 503. Wrong audience, issuer, expiry and revoked credentials are denied. DNS and firewall enforcement require the target trial. |
| Verified identity to camera data | Stateless transport, per-request grants and an enabled-tool allowlist at [SDK dispatch](../../imx_camera_toolkit/_internal/mcp/sdk_server.py). HTTP preview grants confer no MCP privileges. Preview URL discovery is unavailable. | `test_remote_denials_and_rotation` checks both list and call after scope withdrawal on the same bearer, verifies the read count and checks the disabled preview tool. |
| Requests to shared workers | [Admission limits](../../imx_camera_toolkit/_internal/mcp/remote_limits.py) bound ingress, subjects, tools, bytes and time. Detached work retains its reservation until completion. | Remote integration tests cover independent subject budgets, token rotation, upload/reply limits, deadlines, snapshot cancellation and mapper recovery. |
| Writes to shared sensor | Write registration requires a policy and a durable audit callback. The [control adapter](../../imx_camera_toolkit/_internal/mcp/control_adapter.py) limits fields, values and update frequency. | Remote live-control integration, [controller tests](../../tests/unit/test_mcp_live_controls.py) and [audit tests](../../tests/unit/test_mcp_telemetry.py) cover grant denial, failed apply, preserved revision and audit failure. |
| Camera data and identity to logs | [Telemetry](../../imx_camera_toolkit/_internal/mcp/telemetry.py) emits bounded fields and pseudonymous identity. The deployment injects the introspection secret via systemd credentials. | `test_remote_audit_redacts_request_result_and_failure` checks synthetic canaries across logs and metrics. Operator checks extend to proxy, gateway and collector retention. |

## Workstation and CI results

The following command passed 49 tests using in-process ASGI, synthetic
introspection, camera doubles and bounded worker fixtures. Run from the
checkout with the locked development dependencies and the MCP and preview extras.

```bash
uv run --frozen --extra mcp --extra preview pytest --no-cov \
  tests/integration/test_mcp_remote_auth.py tests/unit/test_mcp_live_controls.py \
  tests/unit/test_mcp_host.py tests/unit/test_mcp_telemetry.py
```

- The full host suite passed 481 tests. Four optional NumPy/GStreamer tests
  were skipped and two tests were deselected. Ruff, Black and strict mypy passed.
  The single-reviewer source scan recorded no findings in the ingress, OAuth,
  admission and write-control surfaces reviewed.
- Frozen dependency audit with uv 0.12.20 reported zero known vulnerabilities
  and zero adverse project statuses across 80 packages.
- The frozen all-extras CycloneDX 1.5 export contained 72 components, including
  MCP 2.3.0, Starlette 1.3.1 and Uvicorn 0.52.0. The export can be reproduced
  with the [Quality workflow](../../.github/workflows/quality.yml).
- [CodeQL analysis on PR #130](https://github.com/bi3lu/imx-camera-toolkit/actions/runs/48253399476/job/148129084736)
  succeeded. The open-alert query for that PR merge ref returned zero entries.
  [Distribution build](https://github.com/bi3lu/imx-camera-toolkit/actions/runs/48253398152/job/148129080123)
  also succeeded. GitHub returned no workflow run indexed by the reviewed merge
  SHA and no downloadable artifacts for that Quality run.
- [Prior physical results](jetson-validation.md) cover local stdio on the
  Jetson Orin Nano Super and IMX219-77. The remote release trial remains open.

## Open release gates

| Affected scope and impact | Owner | Required closure evidence |
| --- | --- | --- |
| Remote OAuth access depends on production issuer policy and client registration. | Identity administrator and client owner | Record issuer, client version, canonical audience and date. Verify PKCE, scope reduction, expiry, revocation and credential rotation against the approved issuer. |
| Network reachability, egress and retention depend on the target deployment. | VPN and service operators | On the authorized isolated LAN/VPN run the [second-machine probe](../MCP_SECURITY.md#verify-from-a-second-machine). Record TLS trust, socket permissions, gateway limits and allowed egress. Inspect all log sinks with synthetic canaries and confirm restricted access and expiry. |
| Physical availability, cross-subject fairness and safe control updates depend on the camera and power profile. | Jetson operator | Attach the [two-subject HTTP trial](jetson-inference-validation.md#remote-http-admission-trial), hardware metadata, recovery and browser playback. Include the [live-control gate](../RELEASE_CHECKLIST.md#optional-remote-live-controls-on-jetson) if writes ship. |
| Dependency and static-analysis evidence must match the shipped artifacts. | Release maintainer | Retain candidate SHA, CodeQL alerts and disposition, dated audit and SBOM covering the delivered MCP environment. Link the wheel/sdist build and physical report. |

For each failed check record severity, affected deployment or tool, impact,
owner, correction revision and retest result here before sign-off. Record the
operator, date, exact release SHA and enabled tools with the final decision.
The current review contains no production tokens, log payloads or camera data.
