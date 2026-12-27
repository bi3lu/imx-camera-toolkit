# MCP inference validation on Jetson

Use one physical Jetson with a CSI sensor and one operator-supplied ONNX model
to validate the [shared TensorRT example](../MCP_GUIDE.md#serve-tensorrt-and-production-preview-from-one-jetson-camera)
and measure the effect of MCP on capture, inference, and production preview.
Run the [host and general Jetson gates](../RELEASE_CHECKLIST.md) for the same
revision. This procedure generates evidence for review on the target device.

## Prepare the device

Use the documented Orin Nano Super, IMX219-77, and JetPack 6.2.3 / L4T 36.5.2
baseline where available. Record the actual sensor variant, power mode, clocks,
fan policy, ambient conditions, and display/background workload. Keep the
environment fixed across pairs. Allow the device to cool before starting and
keep other applications off the CSI sensor. Check that JetPack supplies
TensorRT, CUDA, PyGObject, and OpenCV with GStreamer support. The tests also
use `tegrastats`, `ffmpeg`, and the GStreamer Argus, NVMM JPEG, H.264, and HLS
plugins. Use the same Git checkout for the demo, parity, and performance runs.

The operator model needs one float32 NCHW image input usable at
`1 × 3 × HEIGHT × WIDTH` and named outputs supported by both TensorRT and ONNX
Runtime CPU. Its preprocessing must accept stretched RGB at scale `1/255`.
Use the same model trust configuration throughout the run. For a signed
model, set `IMX_MCP_MODEL_PUBLIC_KEY` to the trusted key with the manifest and
signature next to the model and omit `IMX_MCP_ALLOW_UNSIGNED_MODEL`. Use the
unsigned opt-in below only for a trusted local fixture.

Run the setup from the repository root on Jetson in Bash.

```bash
uv venv --python /usr/bin/python3 --system-site-packages --allow-existing .venv
uv sync --frozen --extra production-preview --extra mcp --extra tensorrt-test --group dev
uv run --no-sync imx-camera-build-interop

export IMX_MCP_INFERENCE_HARDWARE=1
export IMX_TENSORRT_INTEGRATION=1
export IMX_CAMERA_SENSOR=IMX219
export IMX_CAMERA_SENSOR_ID=0
export IMX_TENSORRT_ONNX=/absolute/path/to/model.onnx
export IMX_MCP_ALLOW_UNSIGNED_MODEL=1
export IMX_MCP_COOLING='Record the actual fan policy and ambient conditions'
export IMX_MCP_EVIDENCE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/imx-mcp-inference.XXXXXX")"
```

Set `IMX_MCP_INPUT_HEIGHT` and `IMX_MCP_INPUT_WIDTH` for a model with different
dimensions. Both default to 640. Set `IMX_MCP_INPUT_NAME` if an explicit tensor
name is needed. `IMX_MCP_PRECISION` defaults to `fp16`; set it to `fp32` when
required. Save any model-specific parity tolerances before running the checks.
`IMX_MCP_PARITY_RTOL` and `IMX_MCP_PARITY_ATOL` default to 0.02 in FP16 and
0.001 in FP32.

## Check cold and warm startup on Jetson

The HLS and Firefox tests run the [setup command](../MCP_GUIDE.md#prepare-the-model-and-runtime-on-jetson)
in a separate child with a 1200 s limit before starting the 300 s demo scenario.
Inference benchmark trials also prepare before their measured launch. The SDK
initialize timeout stays at 240 s. A setup failure stops the trial. Preserve
its log and exit status, including the first timeout.

For release validation, use the same clean revision, sensor, ONNX digest,
precision, Firefox binary and stock encoder settings for all six attempts.
Start [geckodriver](#browser-playback-during-inference) first. From the
configured Jetson shell run the following command once for the whole matrix.

```bash
export IMX_MCP_DISPLAY_KIND=desktop  # use xvfb only for a virtual display
uv run --no-sync bash tests/hardware/preview_startup.sh
```

The [script](../../tests/hardware/preview_startup.sh) prints a private
`startup.*` root under `IMX_MCP_EVIDENCE_DIR`. It runs HLS, interactive
Firefox and headless Firefox serially. Each mode gets a fresh cache and two
separate directories, `cold/` and `warm/`. A failed attempt remains failed
even if the replay passes. A missing cache or a rebuild cannot qualify as a
warm hit. The script continues after pytest failures and returns nonzero for
any failed or skipped row. Use a new root on retry.

For each row, check the following evidence.

- Require `test.exit` zero, one passing case in `test.xml`, a clean EOF
  (`closed` in the demo directory), and `reopened` after a new capture
  delivers an NVMM frame. Preserve `command.txt` and `test.log` on failure.
- Under `demo/` or `browser-<mode>/`, compare `environment.json` across
  all six rows. Require the same SHA, model and profile, resolved x264 in
  the observations or decode report, and matching browser and driver versions
  across Firefox rows. In each pair require `cache.json` to show a miss
  followed by a hit with identical engine SHA-256. Inspect `prepare.log`
  for verification, lookup, build and deserialization. Check `server.log`
  for cached deserialization, camera open and no build.
- Compare `prepare.json` (setup duration and exit code, null on timeout),
  `initialize.json` (SDK startup including process launch), `startup.json`
  (first fresh tool response), and `first-decode.json` for HLS or
  `observations.jsonl` for Firefox. The first observed decode is timed from
  both setup start and client join in monotonic nanoseconds. It includes
  FFmpeg completion or browser polling delay.
- Require FFmpeg decode on both sides of the HLS calls. Inspect
  `observations.json` for new media, fresh and stale results and the expected
  GPU snapshot denial. Apply the browser checks below to both Firefox pairs.

Record expected and actual results separately for each attempt. Until the
operator FP16 profile passes parity, treat transport results as diagnostic.
Sanitize logs, commands and JUnit before export. Keep the entire cache
directory, private paths, credentials and model on the device. Do not record
video or create GIFs.

## Run the tests

Run these groups serially. The stock demo test uses one real MCP client and a
loopback HLS client. It fetches new segments around the tool calls and decodes
a video frame with FFmpeg. It also checks fresh and stale mapped results, the
GPU JPEG timing rejection, and clean subprocess exit after MCP EOF. Run the
[browser playback trial](#browser-playback-during-inference) separately to
verify WebRTC in the shipped page. Keep the GStreamer peer roundtrip as a
separate measurement.

The parity tests use the generated dynamic fixture and the operator model.
Set `IMX_MCP_PARITY_MODEL_SHA256` to the previously recorded ONNX digest
when reproducing an operator result. Use a fresh evidence directory for each run.
The operator check runs both precisions on one physical frame and feeds ONNX
Runtime a copy of the input binding consumed by each engine. All prepared input hashes
must match. Archive `operator-parity-fp16.json` and `operator-parity-fp32.json`.
For FP16 also archive `operator-parity-fp16-cached.json`.
Each records engine identity, preprocessing, output shapes, finite ranges,
failed element counts, and maximum absolute and relative errors. Relative error
excludes zero references, which are still checked against the absolute tolerance.
The configured precision determines acceptance. The other precision uses its
default tolerances for diagnosis. Qualify an alternative profile only after
operator agreement and a passing run with that profile selected. CPU reads of input tensors are confined to these
reference checks. The CPU CLI smoke tests also decode the actual MCP JPEG and
validate its acquisition age.

```bash
set -o pipefail
uv run --no-sync pytest -v -s \
  tests/hardware/test_mcp_jetson.py \
  tests/integration/test_tensorrt_onnx_parity.py \
  tests/hardware/test_mcp_inference_jetson.py::test_shared_demo_with_active_hls \
  2>&1 | tee "$IMX_MCP_EVIDENCE_DIR/functional.log"

# Continue only with the model digest and precision that passed parity.
run_gpu_trial() {
  local name="$1" test="$2" status=0
  uv run --no-sync pytest -v -s --no-cov \
    --junitxml="$IMX_MCP_EVIDENCE_DIR/$name.xml" \
    "tests/hardware/test_mcp_inference_jetson.py::$test" \
    2>&1 | tee "$IMX_MCP_EVIDENCE_DIR/$name.log" || status=$?
  printf '%s\n' "$status" > "$IMX_MCP_EVIDENCE_DIR/$name.exit"
  return "$status"
}

export IMX_MCP_WINDOW_SECONDS=30 IMX_MCP_REPEATS=3 IMX_MCP_SOAK_SECONDS=3600
run_gpu_trial preflight test_gpu_overload_preflight
```

Run each step separately on the Jetson with the hardened native module,
a free sensor, stable cooling and a passing stock HLS run. Before proceeding,
require exit 0, exactly one passing JUnit case, complete logs and a passing
summary with empty failures. A skipped case can still return exit 0. Check
the model digest and precision against parity and record the engine SHA-256
from the preflight. Compare it with every subsequent inference window.

```bash
run_gpu_trial matched test_matched_mcp_performance
```

At the defaults require 41 passing rows in `matched/summary.json` covering
four component baselines, 24 individual arms, 12 comparisons and the final
`gpu-overload` trial. Check the duration flag in `matched/environment.json`.
Allow 100 ms of sampling jitter at window start and one sampling interval
for the resource span. The first failed budget stops the matrix. Repeat both arms of a failed pair.

```bash
run_gpu_trial soak test_mcp_inference_soak
```

Check `soak/summary.json` for the duration flag, memory and descriptor
growth, and a passing ten-second restart with a different PID and identical
engine digest. The summary remains pending with `passed=false` until the
restart succeeds. Repeat an interrupted soak from zero.

Reserve at least 75 minutes plus time for CUDA interop, TensorRT engine
preparation, Argus startup, and the browser check. Each evidence subdirectory is created once.
Use a new evidence root for a retry and preserve the first attempt.

The 15-second preflight uses the combined GPU profile and the same overload
checks as the matrix. It can warm the engine cache. Its results are diagnostic
only. A failure stops the sequence. Keep the failed attempt and use a new
evidence directory for a retry.

Each HLS window retains the first and last nonempty polls in memory. After
the server exits, FFmpeg must decode one frame from each of two distinct
polls. This keeps decoder work outside the timed interval. Check
`transport.json` for both results and inspect any decoder logs. The
client checks each playlist and segment against Content-Length and records
playlist bytes, segment bytes, polls and nonempty media polls separately.
Check server logs for transfer errors. The line-buffered `resources.jsonl`
must match the window samples. A caught interruption writes `abort.json`
with the exception type, elapsed time since setup began and last complete
sample if available. Use the private trial log for the detailed traceback.
Only a complete `window.json` and a passing summary count toward
acceptance. Check the duration flags separately.

## Qualify FP16 on Jetson

Use the device setup above and the independently approved ONNX digest.
Use a fresh evidence directory for each attempt. Keep the original failure.

```bash
(
  set -eu -o pipefail
  : "${IMX_MCP_PARITY_MODEL_SHA256:?Set the approved ONNX digest}"
  export IMX_MCP_PARITY_MODEL_SHA256
  export IMX_MCP_INPUT_HEIGHT=640 IMX_MCP_INPUT_WIDTH=640
  export IMX_MCP_PRECISION=fp16 IMX_MCP_COMPARE_TF32=0
  export IMX_MCP_PARITY_RTOL=0.02 IMX_MCP_PARITY_ATOL=0.02
  out=$(mktemp -d "$IMX_MCP_EVIDENCE_DIR/fp16.XXXXXX")
  export IMX_MCP_EVIDENCE_DIR="$out"
  git rev-parse HEAD > "$out/revision.txt"
  status=0
  uv run --no-sync pytest -v -s -ra --no-cov --junitxml="$out/parity.xml" \
    tests/integration/test_tensorrt_onnx_parity.py 2>&1 | tee "$out/parity.log" || status=$?
  printf '%s\n' "$status" > "$out/parity.exit"
  exit "$status"
)
```

Require exit zero and two executed, passing cases. Check both FP16 reports
for zero nonfinite pairs and zero failed elements on every named output.
The first runner must build with FP16 enabled. A second runner must reuse
the same serialized engine without rebuilding (`builder_flags` is null).
Require all `checks` to pass, including the engine file digest, runtime
version, GPU compute capability, shape profile, bindings, preprocessing,
prepared input digest and exact repeatability of outputs.

For rank two and above, `failed_channels` groups failures by the last axis
(the six channels for a 1×8400×6 output). Each affected channel reports
the index of the largest finite failing absolute error, or the first
nonfinite pair if there are no finite failures. Interpret the axis using
the graph layout. Check input and binding differences before attributing
errors to precision. If only replay diverges, investigate reuse and stream
synchronization. If both FP16 runs agree but fail against ONNX Runtime,
compare the FP32 diagnostic on the same input. A passing FP32 result alone
cannot identify a faulty operation or qualify FP16. Keep performance sign-off
blocked until the approved profile passes. Record the board, sensor, power
mode, JetPack/L4T, commands and actual results alongside the revision.
Share sanitized evidence only, excluding tensors, models and engines.

### Isolate TF32 in FP16 builds

For a separate diagnostic attempt, run the FP16 block above with
`export IMX_MCP_COMPARE_FP16_TF32=1` inside the subshell before pytest.
Leave `NVIDIA_TF32_OVERRIDE` unset. Allow time for an additional cold build.
Keep all four reports, including `operator-parity-fp16-no-tf32.json`.
Check that this arm missed the cache, kept FP16 enabled, read back TF32
as disabled and recorded schema 4 with `disable_tf32: true`. Compare its
input digest, preprocessing, bindings and failed channels with the default
cold build on that same frame. If both builds disabled TF32, record that
the run provides no flag contrast.

Inspect the diagnostic report even when pytest passes. Its numerical result
does not change the required cold and cached FP16 outcomes or their tolerances.
Unset the comparison flag for ordinary qualification runs.

## Diagnose FP32 parity on Jetson

Use the device setup above. Obtain the expected SHA-256 independently from
the model owner. Run from a fresh shell without a TF32 environment override.
Keep the selected release precision unchanged outside the diagnostic subshell.
Allow time for three independent cold engine builds.

```bash
(
  set -eu -o pipefail
  : "${IMX_MCP_PARITY_MODEL_SHA256:?Set the approved ONNX digest}"
  export IMX_MCP_PARITY_MODEL_SHA256
  export IMX_MCP_INPUT_HEIGHT=640 IMX_MCP_INPUT_WIDTH=640
  export IMX_MCP_COMPARE_TF32=1 IMX_MCP_PRECISION=fp32
  export IMX_MCP_PARITY_RTOL=0.001 IMX_MCP_PARITY_ATOL=0.001
  out=$(mktemp -d "$IMX_MCP_EVIDENCE_DIR/fp32.XXXXXX")
  export IMX_MCP_EVIDENCE_DIR="$out"
  git rev-parse HEAD > "$out/revision.txt"
  status=0
  uv run --no-sync pytest -v -s -ra --no-cov --junitxml="$out/parity.xml" \
    tests/integration/test_tensorrt_onnx_parity.py 2>&1 | tee "$out/parity.log" || status=$?
  printf '%s\n' "$status" > "$out/parity.exit"
  exit "$status"
)
```

Require both pytest cases to execute. Keep all three `operator-parity-*.json`
reports, including failures. Compare `fp32`, `fp16` and `fp32-no-tf32` on
the same physical frame. Verify identical input hashes, preprocessing, model
digest, engine metadata, cache misses and runtime versions. Record the engine
digests. Compare device strides in elements to host strides in bytes using
the appropriate dtype size. Inspect output ownership and first failing indices.
Only share reviewed summaries. Keep tensors and engines private.

The diagnostic requires both FP32 arms to pass every named output at the
declared tolerances. The extra arm explicitly clears TF32 and checks readback.
A missing flag or failed readback prevents qualification. A flag permits math
optimizations without proving a specific kernel used them. If both builds
report TF32 off, the experiment has no TF32 contrast. If only the extra arm
passes, preserve the default failure and repeat before attributing a cause.
If both fail, compare intermediate tensors privately with the model owner.
Keep FP16 qualification separate. This diagnostic never changes the default
builder policy or authorizes a release precision switch.

## Browser playback during inference

On Jetson, complete the device setup above. In a terminal in the graphical
desktop session, start a Firefox-compatible geckodriver with
`geckodriver --host 127.0.0.1 --port 4444`. Keep it running for both trials.
Keep the driver running through both Firefox pairs. Record the Firefox binary
digest and driver version. For the human check use a real desktop, move a
chart in front of the sensor during the interactive trials and note visible
motion and continuity. Xvfb evidence is automated only. Label it separately
and leave the human check open. For individual diagnostic runs outside the
[startup matrix](#check-cold-and-warm-startup-on-jetson), use these commands.

```bash
browser_test=tests/hardware/test_mcp_inference_jetson.py::test_shared_demo_browser_playback
IMX_MCP_BROWSER_MODE=interactive uv run --no-sync pytest -v "$browser_test"
IMX_MCP_BROWSER_MODE=headless uv run --no-sync pytest -v "$browser_test"
```

The test opens the shipped page after encoding starts. Each mode writes
`browser-<mode>/observations.jsonl` under `IMX_MCP_EVIDENCE_DIR`. Inspect the
first positive decoder sample and two samples in the same session with rising
decoded frames, positive dimensions and advancing video time around successful
`camera_status` and fresh `inference_latest` calls. Navigation away must release
the peer within five seconds. A flat element frame counter is acceptable
when RTC decode and the video clock both advance. Missing RTC metrics leave
playback unverified. Locate the first stalled stage using signaling, ICE,
sender RTP, inbound packets, decoder counters and playback time. The `closed` marker records normal return after
MCP EOF. Check the accompanying server log for one camera start and shutdown.

For an interactive trial on the deployment network, open the deployed preview
in the target browser while its MCP client polls those tools. Record the
browser/version, network path and transport. In the console of the authenticated
preview page, sample the following before and after the calls, then close the
tab and check that the server's active client count returns to baseline.

```javascript
const v = document.querySelector("#preview");
const sample = () => ({
  rtc: JSON.parse(v.dataset.webrtc ?? "null"),
  width: v.videoWidth, height: v.videoHeight, seconds: v.currentTime
});
sample()
```

If playback stalls, locate the first stage without progress in the trace:
signaling, ICE, sender RTP, inbound packets, decode, then video clock.
Record advertised H.264 capability and negotiated codec where available.
A missing decoder counter leaves decode unverified. Report interactive and
headless outcomes separately and retain failed attempts with their logs.
The local demo binds to loopback; the network trial uses the configured
deployment's preview origin.

## Profiles and workloads

Capture requests 1920×1080 from Argus at 30 FPS. Output is 1280×720 except in
1080p rows. JPEG quality is 65. Production preview uses H.264 at 4 Mbps with
a 30-frame keyframe interval. It uses the resolved encoder and one loopback
HLS reader polling the playlist four times per second. Record the resolved
encoder from the results. The benchmark uses `auto` unless
`IMX_VIDEO_ENCODER_BACKEND` selects another backend.

| Profile | Trials |
| --- | --- |
| CPU and GPU capture only, GPU capture + TensorRT, GPU capture + HLS | Component baselines without MCP |
| CPU JPEG at 720p and 1080p, GPU JPEG at 1080p | Matched runs with and without MCP status and snapshot traffic |
| GPU TensorRT + HLS + JPEG at 720p | Matched runs with and without MCP status, snapshot and cached inference traffic |
| GPU TensorRT + HLS + JPEG at 720p | Bounded MCP overload followed by a successful status read |
| GPU TensorRT + HLS + JPEG at 720p | Sustained MCP workload for 1–2 hours |

Each pair starts separate capture processes. The baseline omits the MCP
runtime entry point while keeping camera, encoder, JPEG, model, measurement,
and HLS client settings matched. The inference component baseline warms the
device-local engine cache. Inference comparisons require cache hits in both
arms. The default matrix runs three 30-second windows per arm, alternates the
order for consecutive pairs, and treats each pair independently. For a dry
run, `IMX_MCP_WINDOW_SECONDS` accepts 10–300 and `IMX_MCP_REPEATS` accepts 1–5.
Use at least 30 seconds and three pairs for release evidence. The soak defaults
to 3,600 seconds. Use `IMX_MCP_SOAK_SECONDS` to choose up to 7,200 seconds.
Short soak runs down to 600 seconds are available for diagnosis. The soak
relaunches the shared capture in a fresh process and checks it for ten seconds
after closing the original connection.

The regular client offers five `camera_status` and one `camera_snapshot` per
second. The combined profile adds two `inference_status` and five
`inference_latest` per second. Snapshot age is capped at 2,000 ms with 500 ms
of wait, and inference result age is capped at 2,000 ms. The overload trial
offers up to 60 calls per second in batches of four cached result requests.
The client skips expired slots. Each tool rate uses completed calls divided
by measured window seconds. After overload the camera must report `ready`.
The archive excludes raw frames, JPEGs, HLS segments and tensor values.

## Compare the evidence

Review and agree the following gates before collecting release evidence. The
defaults are provisional acceptance targets for this benchmark profile.

| Check | Default gate |
| --- | --- |
| Capture and video encode | At least 27 capture FPS and, where enabled, 25 encode FPS. At most 5% relative FPS loss per matched pair. Capture stays running with zero recovery events. |
| Raw and consumer drops | At most +1 percentage point in the capture drop index, `drops/(captured+drops)`. At most +5 points in inference subscription, HLS segment, and named capture-consumer drop measures. |
| TensorRT throughput and latency | At most 5% relative throughput loss. Mean and p95 for runner duration and frame-to-result time may each increase by at most the greater of 2 ms or 15%. |
| Runner ownership | No inference failures, off-worker calls, or repeated frame sequences. Runner completions reconcile with successful worker calls, allowing one in flight at a sample boundary. |
| HLS and JPEG progress | At least one downloaded HLS segment per two seconds, zero missing requested assets, and publications from enabled JPEG branches. HLS diagnostic counts are segment counts. |
| Normal MCP traffic | At least 90% of each requested rate. Client round-trip p95 at or below 100 ms for both status tools, 300 ms for latest inference, and 1,000 ms for snapshot. All calls have the expected outcome. |
| Bounded overload | At least 45 requests per second offered. A mix of successful and `rate_limited` results, p95 at or below 300 ms, and a successful status call after a quiet period. |
| Resident memory and descriptors | At most +64 MiB peak process RSS per matched pair. During soak, at most +32 MiB between early and late five-minute median RSS, and at most +2 in the descriptor high-water mark. Inspect the full series for sustained growth. |
| Comparable device state | Same resolved video encoder, warm-cache status, power and cooling configuration. Each initial thermal zone reading differs by at most 5 °C within a pair. |

Raw window files include start/end camera, stage and consumer counters, server
process CPU time, device GPU usage sampled by `tegrastats`, and one-second
RSS, file-descriptor and thermal readings. CPU percentage is expressed in
units of one logical core. Capture stage means come from cumulative counter
deltas. Inference means use each completion inside the measurement window.
Inference p95 uses one-millisecond histogram upper bounds, with a separately
identified overflow bucket. MCP tool timings include the client and stdio
round trip. Use the general Jetson benchmark for the publication-to-consumer
capture p95.

Archive the environment files, raw `window.json` and `transport.json` files,
pair deltas, tool and health observations, parity output, process logs, and
a report. Record skipped configurations and any retries. Include the observed
capture mode, cooling/power metadata, engine cache condition and client details
with the report. A failed comparison, parity check, or resource gate blocks
the performance claim for that profile.

The GPU snapshot tests expect `snapshot_unavailable` with
`timing_unavailable`. This confirms the current contract and leaves the
successful GPU MCP JPEG check pending until exact acquisition-time
provenance is verified under drops and recovery.
[GPU snapshot timing gate](../adr/ADR-mcp-bounded-jpeg-snapshots.md#verification)

## Remote HTTP admission trial

Run this trial after a test deployment of the authenticated remote MCP
app is available on the physical Jetson. Use the same capture, TensorRT,
HLS and JPEG profile, sampling, matched-pair setup and device gates above.
Reuse the application-owned binding for both HTTP subjects. Keep the HTTP
listener, TLS and approved issuer configuration fixed between the quiet and
loaded arms. Use two verified subjects with the appropriate tool grants and
keep credentials, images, and tensors out of the evidence.

1. Measure one quiet arm with the remote app and preview running. In the
   normal arm, offer the regular combined workload above over HTTP. Split
   the rates across two subjects and record upstream introspection latency
   alongside client round-trip latency.
2. In the overload arm, have the first subject offer at least 45 requests per
   second through bounded client concurrency. Offer five status requests per
   second from the second subject. Record both offered rates and outcomes by
   subject, including HTTP `429` and `503` and successful responses. Require
   that the second subject completes at least 90% of its status requests
   and that capture, inference, and HLS meet the matched device gates.
3. Stop the overload and confirm both subjects can make a successful status
   call after the advertised retry interval. Repeat the comparison in three
   30-second pairs and retain the actual rates, p95 latencies, response
   counts, process resource samples and physical gate deltas.

The supplied Jetson harness drives stdio. Use the deployment HTTP client
for this additional trial and retain its version and workload settings with
the evidence. The remote budgets and outcome mappings are documented in the
[OAuth ADR](../adr/ADR-mcp-remote-oauth.md#request-budgets).
