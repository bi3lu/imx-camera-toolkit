# Remote MCP deployment validation report

Copy this form into a restricted evidence directory for each candidate and
attempt. Keep failed attempts. Start with every row BLOCKED. Mark a row PASS
only after reviewing all its evidence. Record an observed violation as FAIL.
Keep remote exposure disabled until the [security review](remote-security-review.md)
and all applicable checks are complete.

| Gate | Owner | Result | Actual outcome, evidence or missing input and rerun |
| --- | --- | --- | --- |
| 7. Deployment, identity and browser | Deployment and second-machine operators | BLOCKED | |
| 8.1. Matched load | Jetson and client operators | BLOCKED | |
| 8.2. Fairness and reconnect | Jetson and client operators | BLOCKED | |
| 8.3. Physical writes | Sensor operator | BLOCKED | |
| 8.4. Audit and expiry | Collector operator | BLOCKED | |
| 8.5. Durable write failures | Deployment operator and security reviewer | BLOCKED | |

## Run record

- Record UTC start/end, candidate and deployment SHAs, configuration revision,
  machine roles, operator names, client and gateway versions, issuer, exact
  HTTPS resource, allowed origin, CA version, enabled tools and grants by alias.
- Record board, JetPack/L4T, sensor and mode, resolution, negotiated FPS,
  power mode, encoder, TensorRT version, precision and model and engine digests.
- Repeat the row below for every case. Include client configuration and exact
  rerun commands with private paths replaced by environment variable names.
  Use monotonic intervals for rates and deadlines. Keep credentials, raw
  requests, private paths, model outputs, images and recordings out of reports.

| Gate / attempt / UTC | Command or operator action | Expected | Actual / exit code | Sanitized artifact | Result / owner / rerun |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

Start the collector expiry clock early with an approved synthetic marker.
Wait for gate 7 before running authenticated workloads or writes. The stock
observer service lacks the shared GPU worker and control binding. Qualify
the actual embedded application and repeat gate 7 after changing deployments.

## 7. Deployment, identity and browser

1. On the isolated deployment check the [service and proxy](../MCP_SECURITY.md),
   single owner, socket permissions and unrelated-user denial, VPN binding,
   gateway limits, restricted egress and fail-closed configuration.
2. On the second machine use the registered client for discovery, authorization
   code with PKCE and exact resource binding. Follow the
   [TLS probe procedure](../MCP_SECURITY.md#verify-from-a-second-machine).
   Save the probe exit code and reviewed outcome. It requires a working
   observer and a separate valid unscoped identity.
3. With the real client verify scope step-up, list and direct call after grant
   withdrawal, 403 for insufficient scope on an enabled call, 401 for missing,
   expired, revoked or incorrectly bound credentials, and 503 during controlled
   issuer outage. Verify recovery. Compare camera callback counters before
   and after each denial. Require zero invocations attributable to denied calls.
   Repeat after bearer renewal, issuer rotation, introspection secret rotation,
   certificate renewal and restart. Record retired and current outcomes separately.
4. Verify preview URL discovery is absent from listing and unavailable by
   direct call. Confirm a fresh data-free login, anonymous media and signaling
   denial, independent preview and MCP grants, and a session-only HttpOnly
   cookie. Record [decoder progress](jetson-inference-validation.md#browser-playback-during-inference)
   during calls and after MCP disconnect, then peer cleanup on tab close.

## 8.1. Matched load

Require qualified parity and the working shared TensorRT, HLS and JPEG profile.
Use the deployment HTTP client for the [physical trial](jetson-inference-validation.md#remote-http-admission-trial).
Alternate quiet and loaded order across three 30-second pairs. Split the
combined rates of 5 camera status, 1 snapshot, 2 inference status and 5 latest
calls/s between A and B. Use one row per arm, subject and tool, including
timeouts and client failures. Count only successful tool results as successes.

| Pair / arm / seconds | Subject / tool | Offered / admitted / successful per second | HTTP and tool outcome counts | Client / introspection p95 ms | Physical deltas and resource series |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

Attach start/end counters, decoder progress, temperatures, drops, recoveries,
throughput, timings, RSS and descriptor samples. Evaluate each pair against
the [physical budgets](jetson-inference-validation.md#compare-the-evidence).

## 8.2. Fairness and reconnect

Repeat the table for three 30-second overload comparisons. Use bounded
concurrency. Require A ≥45 attempts/s and B five status attempts/s with
≥90% success per window (at least 135 of 150). Verify A retains the same
15/s budget, burst 16 and two concurrent slots across token replacement.
Distinguish 429 limits from 503 shared saturation. Record both subjects'
successful status calls after Retry-After. Check the [request budgets](../adr/ADR-mcp-remote-oauth.md#request-budgets)
including 64 KiB fixed and streamed uploads, 768 KiB replies, four-second
deadline and reservations through detached snapshot and mapper completion.

Run a separate 3,600–7,200 s authenticated combined trial. Declare the
reconnect deadline before starting. Disconnect and reconnect each client,
renew credentials, repeat discovery, an allowed and a denied call, and verify
retired credentials stay denied. Record each event below.

| Elapsed s / subject | Event | Deadline / recovery ms | Outcome | Workers / sessions / camera owners | Sample reference |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

Require continued capture, inference and playback, recovered admission and
one camera owner. Attach the full time series. Compare first and last 300 s
windows for median RSS growth ≤32 MiB and peak FD growth ≤2.

## 8.3. Physical writes

Require [effective controls](../RELEASE_CHECKLIST.md#verify-effective-live-controls),
operator approval and a working durable sink before any remote write.
Exercise one approved atomic change, identical no-op, restart-required reset,
invalid field/value, cooldown, concurrent attempts and observer denial.
Require one revision per committed change, unchanged state on no-op or
rejection, no unauthorized controller invocation, continuous consumers and
no reopen during live updates. Verify automatic response after deliberate reopen.

| Case / response ID | Expected / actual revision before and after | Controller calls | Intent / result | Consumer progress / restarts |
| --- | --- | --- | --- | --- |
| | | | | |

## 8.4. Audit and expiry

Follow the [audit procedure](remote-audit.md). For success, denial, limit,
timeout, cancellation and controlled mapper failure correlate X-Request-ID
with terminal outcome and latency. For disconnects without a response use
the server event and trial window. Account for ingress sampling and sink
counters. Inspect backend, proxy, gateway, collector, metrics, rotations and
backups for allowlisted fields, pseudonyms, bounded storage and labels,
restricted readers and absence of sensitive markers. Keep this gate BLOCKED
until actual expiry has been observed at every retaining destination.

| Sink | Marker inserted UTC | Configured TTL / expiry due UTC | Last present / first absent UTC | Access / redaction evidence |
| --- | --- | --- | --- | --- |
| | | | | |

## 8.5. Durable write failures

Use an isolated test instance with the same write prerequisites. Repeat the
revision table with sink failure counters. Fail intent acknowledgement and
verify zero controller calls. Fail result acknowledgement after commit and
verify preserved revision and blocked subsequent writes. Reconcile unmatched
intent against controller state, restore the sink, restart and verify a new
authorized write and its audit records.

## Decision

Record deployment operator, second operator and security reviewer decisions
with dates and candidate SHA. For each blocking finding attach impact, owner,
correction SHA and rerun evidence. Leave sign-off open for missing results,
unobserved expiry or unresolved P0/P1 findings.
