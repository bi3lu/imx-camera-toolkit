# CPU/GPU release checklist

Use this checklist before tagging a release that changes either stable capture
path. A host-only green workflow is not sufficient evidence for Jetson support.

Use the [candidate report](release-candidate-report.md) to verify the Quality
artifact before installation and record independent reader and client results.

## Host gate

```bash
uv lock --check
uv run ruff check .
uv run black --check .
uv run mypy imx_camera_toolkit tests
uv sync --extra preview --group dev --frozen
uv run --no-sync pytest tests/unit tests/integration \
  -m "not hardware and not benchmark"
uv sync --extra preview --extra mcp --group dev --frozen
uv run --no-sync pytest tests/unit tests/integration -m "not hardware and not benchmark" \
  --cov=imx_camera_toolkit/_internal --cov-report=term-missing \
  --cov-fail-under=70
uv audit --frozen
uv build
uv export --all-extras --format cyclonedx1.5 --frozen \
  --output-file dist/sbom.cdx.json
```

## Jetson gate

Run the `Jetson hardware validation` GitHub Actions workflow on a self-hosted
runner labeled `jetson`. Manual and scheduled runs use the trusted default branch. Manual runs select the connected IMX219 or IMX477 and
provide a local ONNX model path. The weekly trusted-branch run reads
`JETSON_SENSOR`, `JETSON_SENSOR_ID`, `JETSON_ONNX_MODEL_PATH`, and
`JETSON_BENCHMARK_SECONDS` repository variables. The workflow must verify:

- JetPack 6.2.3 / Jetson Linux 36.5.2 is installed on the runner;
- NVMM capture at 1280x720 and 1920x1080 at 30 FPS;
- simultaneous TensorRT and H.264 production preview using the resolved
  NVENC/x264 backend, with engine preparation on the main thread, inference on
  its consumer thread, and CUDA overlay rendering on the GStreamer thread;
- rolling HLS playlist and segment reads during GPU overload and the sustained
  soak, with complete HTTP bodies matching the declared lengths;
- WebRTC decode smoke test with matching SDP fmtp, real RTP counters, a
  late-joining peer, and a subscription beginning mid-GOP;
- TensorRT/ONNX Runtime output parity;
- native CUDA interop build against the installed JetPack headers;
- benchmark JSON containing CPU, GPU, FPS, drops, mean latency, and p95 latency.

Keep this runner dedicated and preferably ephemeral or reset between jobs. It
must not hold deploy keys, release credentials, or unrelated private data: the
workflow executes repository code directly on physical hardware and must never
run automatically for untrusted pull requests. The scheduled run executes only
the repository default branch. Restrict runner access to this trusted workflow and ref in the runner group settings.

Archive the benchmark together with `nvpmodel -q`, `jetson_clocks --show`,
JetPack/L4T version, sensor, cooling state, model hash, and TensorRT version.

### GPU benchmark accounting

Run the [Jetson workflow](../.github/workflows/jetson-hardware.yml) resource
step with Python stdout capture to isolate native Argus output. Preserve
`benchmark.json` and `benchmark-gpu.log` per attempt. Require exactly one
CPU and GPU row at each of 1280×720 and 1920×1080 with 300 receives each
at a requested 30 FPS. Check measured FPS against `frames / duration_seconds`
and review latency and resource fields with the
[measurement definitions](../imx_camera_toolkit/_internal/camera/README.md#gpu-capture-benchmark).

For each GPU row verify `initial < first <= last <= final` and
`captured_frames = final - initial`. Reconcile any excess over `frames`:

- `first - initial - 1` captures skipped before the first receive,
- `last - first + 1 - received` sequences skipped between receives,
- `final - last` captures counted before the final snapshot after the last receive.

A slow consumer can leave gaps or a pending frame. `dropped_frames` counts
source drops separately. Investigate missing diagnostics, negative differences
or unexplained gaps before sign-off. Keep baseline and candidate evidence separate.

## Release gate

- The local MCP SDK decision is accepted for the tested Jetson configuration.
  Verify the final release candidate against the recorded baseline and
  collect evidence for the outstanding Jetson checks.
  [SDK decision](adr/ADR-mcp-python-sdk-runtime.md) ·
  [Physical baseline](mcp/jetson-validation.md#remaining-release-checks)
- Confirm `GpuCamera()` remains usable without a feature flag and reports the
  stable NV12/NVMM contract.
- Confirm `preview`, `snapshot`, and `test` accept both `--backend cpu` and
  `--backend gpu`.
- Update the tested hardware matrix without promoting untested sensors.
- Review package version consistency and the release notes in the pull request.
- Build wheel and source distribution from a clean checkout.
- Inspect wheel contents for native sources, browser assets, public modules,
  and the absence of the legacy top-level `packages` namespace.
- Configure the `pypi` GitHub environment and the matching PyPI Trusted
  Publisher before publishing the first release. Do not add a long-lived PyPI
  token.
- Confirm Python CodeQL, Ruff security rules, and the dependency audit pass
  with no known vulnerability. Re-enable dependency review only after the
  repository dependency graph is enabled.
- Confirm the release build emits a CycloneDX SBOM and every third-party GitHub
  Action remains pinned to a full commit SHA.
- Build native CUDA interop with hardening enabled and verify `GNU_RELRO`,
  `BIND_NOW`, and a non-executable stack; run the [Jetson native teardown diagnostics](../imx_camera_toolkit/_internal/inference/README.md#jetson-native-teardown-diagnostics) and archive the complete process results.
  Require seven clean exits within 180 seconds each, verified module hashes,
  loader order and a successful sensor reopen. Review import stack deltas
  privately. Record dependency failures as FAIL pending written release-owner
  disposition and retest after an approved update.
- Create a signed tag only after both CI workflows pass.
- Never publish or share cached TensorRT `.engine` files as portable assets.

## MCP release gates

Record the full candidate SHA, workflow run links, artifact hashes, date and reviewer for each stage. List every skipped, failed or deferred check with its reason and affected configuration. The release maintainer signs off each advertised profile against evidence from the same revision.

| Stage | Required candidate evidence and approval |
| --- | --- |
| Local stdio | Attach Quality's six host reports (core and MCP on Python 3.10–3.12), passing lint, typing, CodeQL and dependency audit, and the tested wheel, sdist and CycloneDX SBOM. The hardware operator confirms the packaged camera smoke and independent client results on the named board and sensor. Pending physical evidence blocks a verified Jetson row. |
| Local MCP recovery | Archive six completed sessions, the control windows and cleanup results from the [physical reconnect soak](mcp/reconnect-soak.md). Review resource trends and recovery deadlines on the release candidate. |
| Cached inference | Attach both precision reports from the [operator-model parity procedure](mcp/jetson-inference-validation.md#run-the-tests) and require the selected release profile to pass. Attach matched baseline/loaded trial JSON, overload recovery and a 1–2 hour soak with RSS and capture counters. The operator records the model, runtime, power mode and cooling. Missing or failed trials block performance and sustained-operation claims for that configuration. |
| Remote HTTP | The deployment operator and security reviewer approve the actual issuer, second-machine TLS client, subject isolation, audit and limits using the remote procedure below. Keep remote deployment unverified until the signed-off report and physical trials are available. |

Follow the [JUnit export procedure](#export-sanitized-jetson-junit-reports) before sharing operator reports. The Jetson artifact includes the checked-out SHA, hardware metadata, JUnit reports with skip reasons and a standalone four-row capture benchmark JSON on a successful run. Review partial uploads alongside the job result. Run the longer inference and remote procedures separately and attach their JSON to the same candidate record.

- Review the [compatibility matrix](MCP_COMPATIBILITY.md) against the candidate and refresh the evidence required by the [release policy](adr/ADR-mcp-release-policy.md).

- Before publishing a [README recording](mcp/local-demo.md#record-the-release-candidate), check the visible scene and metadata against the approved take and obtain maintainer approval. Include inference footage only after its physical gate passes.

The [November 25, 2026 Jetson run](mcp/jetson-validation.md) passed the
packaged CPU smoke, SDK and native coexistence, local protocol and client
checks, CPU/GPU capabilities, shared ownership, JPEG timing and matched
performance trials at commit `0a22d91`. See the evidence page for the
remaining production workflow checks and the limits of the tested profile.

When validating the final release candidate, use the following checks to
compare against that baseline.

- Run the packaged CLI smoke with the `mcp` extra and JetPack system packages
  available. The test starts the observer and snapshot launches in sequence
  and emits protocol, status, capability and JPEG metadata as JSON.

  ```bash
  IMX_CAMERA_SENSOR=IMX219 IMX_CAMERA_SENSOR_ID=0 \
    .venv/bin/python -m pytest -m hardware -s --no-cov \
    tests/hardware/test_mcp_jetson.py
  ```

- Compare `camera_capabilities` with the installed sensor, driver mode
  descriptors and read-only Argus inspection. Verify the active CPU and GPU
  frame formats after publication with preview off and on. Record operating
  resolution, FPS, observed control support and JPEG timing support.
  [MCP capability contract](mcp/README.md#camera-capabilities)
- Run the selected SDK and stdio profile checks in
  [local transport ADR](adr/ADR-mcp-local-sdk-and-transport.md#workstation-interoperability-evidence)
  against the packaged host. Record supported client and protocol versions,
  JPEG decoding and metadata, unsupported revision handling, cancellation,
  clean stdout, EOF and relaunch. Verify partial startup cleanup, the 64 KiB
  input limit and eight outstanding request limit, and shutdown with a
  blocked output pipe. Repeat the
  [independent Go client probe](adr/ADR-mcp-local-sdk-and-transport.md#synthetic-camera-host-results)
  and record the negotiated revision and decoded JPEG dimensions.
  [Stdio transport tests](../tests/integration/test_mcp_stdio.py)
- Verify the wheel and source distribution in clean Python 3.10–3.12
  environments. With the base install, check core imports, MCP help and the
  missing-runtime message. With the `mcp` extra, check SDK and types versions,
  invalid launch arguments and a synthetic stdio exchange through the CLI.
  [Local installation and launch](mcp/README.md#local-stdio-launch)
- Ask a reader who did not write the [local observer guide](MCP_GUIDE.md) to
  run both example commands on a working Jetson with dependencies already
  installed. Record the elapsed time from opening the guide to verifying
  ready status and opening the saved JPEG, along with any unclear steps.
  The target is 15 minutes or less.
- Verify tool registration against the scope names and admin
  behavior in the [MCP access policy](adr/ADR-mcp-threat-model-and-access-policy.md).
  Record protocol tests for observer defaults, explicit snapshot opt-in,
  direct-call denials, disabled tools and the selected local transport boundary.
  Confirm the local rate and concurrency limits, slot release after
  cancellation or deadline, and the inclusive UTF-8 response limit.
  [Camera tool protocol tests](../tests/integration/test_mcp_camera_tools.py)
- Verify that the packaged tools return the documented domain
  errors for invalid arguments, exhausted tool budgets, expired deadlines and
  unexpected failures. Verify that diagnostics stay private and malformed
  requests use JSON-RPC errors. [MCP error contract](mcp/README.md#errors-and-mcp-representation)
- Confirm that `camera_status` reports the configured CPU or GPU path and
  reaches `ready` after that run's first raw frame. Check the stopped state
  and confirm a restart requires a new publication.
- Overlap two calls on one stdio connection and record one Argus session
  and one standalone shutdown. Verify a borrowed camera continues
  publishing after host shutdown.
  [Camera ownership smoke checks](adr/ADR-mcp-camera-ownership.md#verification)
- Decode a CPU MCP snapshot and confirm acquisition age, fixed-source
  constraints and matching metadata. Verify GPU HTTP JPEG delivery and the
  built-in GPU MCP snapshot rejection `timing_unavailable`.
  [Snapshot verification](adr/ADR-mcp-bounded-jpeg-snapshots.md#verification)
- Compare the matched capture and preview profiles with the recorded
  [performance baseline](mcp/jetson-validation.md#matched-performance-trials).
- Verify that the local SDK requires `mcp:inference:read` for
  `inference_status` and that polling leaves worker ownership and result
  publication with the application. Before releasing mapped results, verify
  the provenance and payload checks.
  [Inference status contract](mcp/README.md#inference-status) ·
  [MCP threat model](adr/ADR-mcp-threat-model-and-access-policy.md#threats-and-acceptance-evidence)
- Before releasing `inference_latest`, verify the mapper's JSON limits, sanitized
  failures and admission after a timeout or disconnect. Check the inclusive
  freshness boundary, expiry during mapping, and unknown JPEG correlation
  when sequences coincide. Measure inference polling alongside capture and
  preview on Jetson before claiming performance.
  [Latest result contract](mcp/README.md#latest-inference-result) ·
  [Application inference payload contract](mcp/README.md#application-inference-payloads)
- Run the embedded TensorRT example on Jetson. Record the sensor, JetPack/L4T,
  frame size and FPS, power mode, preview transport and encoder, model digest,
  and cache state. Keep browser playback active while an MCP client reads
  camera status and mapped inference, confirms a stale or absent result, and
  verifies the GPU JPEG behavior. Confirm one Argus start and shutdown in
  consumer-before-capture order on EOF. A successful GPU MCP JPEG requires
  verified acquisition timing for that exact JPEG under drops and recovery.
  Archive all six [cold and warm trials](mcp/jetson-inference-validation.md#check-cold-and-warm-startup-on-jetson)
  for HLS and both Firefox modes. Require sensor reuse after each trial and a
  separate human moving-chart observation on a real desktop. Keep Xvfb labeled.
  [Embedded example procedure](MCP_GUIDE.md#serve-tensorrt-and-production-preview-from-one-jetson-camera) ·
  [Snapshot timing gate](adr/ADR-mcp-bounded-jpeg-snapshots.md#verification)
- After operator-model parity and stock HLS pass, review the 15-second
  overload preflight, the default 41-row CPU/GPU matrix and the 1–2 hour
  soak with a fresh ten-second restart in order. Require one passing JUnit
  case and exit 0 per step. Archive raw windows, journals, transport counts,
  engine digests and pair deltas. Exclude media, models and engine caches.
  [Jetson MCP inference validation](mcp/jetson-inference-validation.md)
- Before enabling the remote profile, record the security review and passing
  evidence for issuer and audience validation, scope enforcement, trusted
  proxy and origin policy, request limits, redaction and audit retention.
  Confirm the approved issuer, canonical HTTPS resource URI and client version.
  Verify the client's authorization-code flow with PKCE, resource binding,
  scope step-up and credential rotation against that issuer.
  Inspect backend, proxy and collector logs using synthetic sensitive values.
  Confirm response ID correlation, restricted access, log expiry and the
  handling of audit sink failures for any enabled write tools.
  Run the matched Jetson HTTP trial with two verified subjects. Record
  throttling, second-subject access and recovery alongside the camera,
  inference and preview metrics.
  Include control and preview authorization tests for any such tools shipped.
  [Remote validation report template](mcp/remote-validation-report.md) ·
  [Remote security review and open gates](mcp/remote-security-review.md) ·
  [TLS deployment and second-operator trial](MCP_SECURITY.md) ·
  [Remote MCP OAuth ADR](adr/ADR-mcp-remote-oauth.md) ·
  [Remote audit and telemetry](mcp/remote-audit.md) ·
  [Remote Jetson trial](mcp/jetson-inference-validation.md#remote-http-admission-trial)

### Optional remote live controls on Jetson


### Verify effective live controls

On Jetson reserve the camera, verify the Argus ID and corresponding
`/dev/videoN` identify the same physical sensor and confirm approval for that
sensor, explicit mode, 1280×720 at 30 FPS and both fixed settings. Check the
active driver limits and device-tree gain scale. Set `IMX_CAMERA_SENSOR`,
`IMX_CAMERA_SENSOR_ID`, `IMX_MCP_APPROVED_MODE`, `IMX_MCP_TEST_EXPOSURE_US`
and `IMX_MCP_TEST_GAIN` (linear). Keep values and raw logs private.

If supported, set `IMX_MCP_SENSOR_METADATA` to an installed, trusted site
module with a nonblocking `read(buffer)` returning the current source
Gst.Buffer's effective `(exposure_ns: int, analog_gain: float)` or `None`.
Use documented sensor metadata only. Never retain the buffer, map pixels,
write files from the callback or substitute property or V4L2 readback.
Record provider provenance, line duration and gain quantization privately.
Set absolute `IMX_MCP_EXPOSURE_TOLERANCE_NS` and `IMX_MCP_GAIN_TOLERANCE`
from these bounds before testing. No vendor reader ships with this test.
Missing or partial metadata leaves physical sign-off **BLOCKED** even if
pytest exits successfully with a skip.

Run separately in the prepared JetPack environment, with unbuffered native
output. Confirm sensor release and reset the lighting between processes.

```bash
umask 077
stdbuf -oL -eL .venv/bin/python -m pytest -s -ra -m hardware --no-cov \
  tests/hardware/test_mcp_jetson.py::test_live_controls_preserve_shared_capture
IMX_MCP_DIRECT_ARGUS=1 stdbuf -oL -eL .venv/bin/python -m pytest -s -ra -m hardware --no-cov \
  tests/hardware/test_mcp_jetson.py::test_direct_argus_ranges
```

- Compare negotiated caps, actual Argus mode and measured source PTS cadence
  (27–33 FPS diagnostic band) against the request. A mode's maximum FPS alone
  cannot establish delivery rate. Check one committed revision, no-op, both
  denied resets, unchanged live source, zero recoveries and raw/JPEG progress.
- Choose lighting that distinguishes both automatic values from the target.
  Each phase discards 30 buffers then checks 30 within a five-second total
  bound. Require all fixed samples within tolerance. On fresh automatic
  capture change lighting within three seconds of the prompt and hold it
  steady. Check unlocked AE, cleared ranges and a median response.
- The direct probe sets just the two equal-endpoint range strings on the
  running GObject. Correlate any invalid maximum gain or exposure warnings
  with the individual setters, sampling and shutdown. Compare against the
  toolkit's V4L2 path. Investigate both warnings before sign-off. Preserve
  separate exit codes, logs, SHA, environment and sanitized summaries.
- With the deployed issuer and TLS proxy, repeat the operator call, no-op,
  rejected reset and observer denial while the application's consumers run.
  Correlate the committed revision and field names with the durable audit
  result. See the [control contract](mcp/README.md#remote-live-camera-controls).

### Export sanitized Jetson JUnit reports

On the workstation, keep the original reports, logs and checksums private.
Use only trusted local pytest XML. Set `RAW` to the original report directory,
`EXPORT` to a new directory outside it and `PRIVATE_LIST` to a private UTF-8
file outside both directories. List one exact value per line, including checkout
and temporary paths, usernames and any sensitive values in output or parameters.
The [exporter](../tests/hardware/sanitize_junit.py) masks suite hostnames
automatically. It matches literal decoded values, so review encoded variants
and any free text separately.

```bash
(
  set -eu
  umask 077
  mkdir "$EXPORT"
  for report in "$RAW"/*.xml; do
    python3 tests/hardware/sanitize_junit.py "$report" "$EXPORT/${report##*/}" \
      --redactions "$PRIVATE_LIST"
  done
)
```

Check every report against its pytest log for case outcomes, counts and elapsed
time. Keep retries separate. Review skip reasons and tracebacks for private
data. Sanitize companion files separately. Avoid global replacements on
serialized XML. If only damaged exports survive, preserve the original archive,
document any targeted recovery in a separate copy and reconcile it with logs.

After review, generate and verify `SHA256SUMS` over the final exported files
excluding the manifest itself. Archive the directory with its manifest, then
record and verify the archive SHA-256 separately. Verify the manifest again
after extraction before sharing.
