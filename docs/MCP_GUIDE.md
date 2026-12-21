# Local MCP camera observer

Run the [Python example](../examples/mcp_local_observer.py) on a Jetson with a
working CSI camera to check its status and capabilities and save an optional
JPEG. The client starts the installed `imx-camera mcp` command, which owns one
CPU camera for that connection.

Check the tested JetPack, Python and client combinations before installation. [MCP compatibility matrix](MCP_COMPATIBILITY.md)

## Set up on Jetson

Use the JetPack system Python so capture can use the JetPack-provided
OpenCV with GStreamer, the Argus/GStreamer plugins, and PyGObject. Install
`uv` and use a checkout containing this guide. The toolkit supports Python
3.10–3.12 and the `mcp` extra pins SDK 2.3.0 with matching types.

From the repository root on the Jetson, create the environment and check the
CLI. If your existing environment already uses JetPack's system interpreter
with system packages enabled, run only the last two commands.

```bash
uv venv --python /usr/bin/python3 --system-site-packages .venv
uv sync --frozen --no-dev --extra mcp
.venv/bin/imx-camera mcp --help
```

If you install from a built wheel, use the same Jetson environment and its
`mcp` extra, then run the example from the corresponding checkout.
[Wheel installation](mcp/README.md#local-stdio-launch)

## Run the example on Jetson

Stop any application using the selected CSI sensor. Use the Argus sensor ID
for your connection, which is `0` on the tested setup. First run the default
observer profile.

```bash
.venv/bin/python examples/mcp_local_observer.py --sensor-id 0
```

The JSON report should show protocol `2026-07-28`, tools `camera_status`
and `camera_capabilities`, and a camera whose state is `ready` and backend is
`cpu`. Capabilities should show `frame_format` as `BGR_CPU` and
`snapshot.configured` as false. The standalone CLI can report the sensor model
and control details as unknown.

Once that command exits, enable snapshots explicitly by choosing a new file
in a directory where you want to store a camera image.

```bash
.venv/bin/python examples/mcp_local_observer.py --sensor-id 0 \
  --snapshot-output snapshot.jpg
file snapshot.jpg
```

The JSON report should now list `camera_snapshot` too. Its `snapshot` object
contains the JPEG dimensions, byte count, frame sequence and age in
milliseconds. The saved file should be a 1280×720 JPEG matching the reported
dimensions. Open it in a local image viewer to verify the captured image.
Use a new filename for another run. The example creates the file exclusively
and leaves existing files intact. Each invocation closes its child
connection and releases the camera when finished.

## Configure another local client

Set the client's executable to the absolute path of the installed
`.venv/bin/imx-camera`. Set its arguments to `mcp`, `--sensor-id`, and `0`
for the default observer profile. Append `--enable-snapshot` to enable the
JPEG source and grant `mcp:snapshot:read`.

Run the trusted client on the Jetson under an account that can access the
camera. It launches the command with private POSIX stdin and stdout pipes
and a separate stderr stream. Stdio carries MCP JSON-RPC and requires no HTTP
listener or network token. Closing the child's stdin requests graceful
shutdown. To reconnect, launch a new child after the old one exits. Keep
requests for the same sensor on the same connection while it is open.
[Local access policy](adr/ADR-mcp-threat-model-and-access-policy.md#local-profile)

| Tool | Result |
| --- | --- |
| `camera_status` | Capture lifecycle, backend, recent FPS and drop counters. |
| `camera_capabilities` | Known sensor information, active frame format, declared control support and snapshot limits. |
| `camera_snapshot` | Metadata plus one `image/jpeg` content block with base64 data, when enabled and granted. |

Omit the camera ID or use `camera_id: "primary"`. The standalone JPEG source
uses fixed output dimensions of 1280×720 and quality 65. Width and height
requests are upper bounds. A requested quality is an exact encoder setting.
The example uses `max_age_ms: 2000` and `wait_ms: 500`. Age is elapsed time
since acquisition on the server's monotonic clock. The wait gives the server
time to find a qualifying frame. The JPEG ceiling is 512 KiB before base64
and the serialized response ceiling is 768 KiB.
[Tool inputs, limits and output formats](mcp/README.md#camera-snapshot)

## Troubleshoot

| Symptom | What to check |
| --- | --- |
| The client disconnects during startup. | Read the child's stderr. Verify JetPack packages and capture with the [deployment guide](GPU_CAMERA_YOLO_GUIDE.md), check the Argus sensor ID, and close any other process using the sensor. |
| The CLI reports a missing or incompatible SDK, or installation rejects the interpreter. | Run the example with the same interpreter that installed the toolkit and its `mcp` extra. The server requires `mcp` and `mcp-types` 2.3.0. On the tested Jetson, use JetPack's Python 3.10.12 with access to system packages. |
| Discovery omits `camera_snapshot`, or a direct call to it returns a JSON-RPC lookup error. | Restart with `--enable-snapshot` or use the example's `--snapshot-output` option. |
| An enabled tool returns `permission_denied`. | Check the host's grant for that tool. The default observer scope is `mcp:camera:status`; snapshot access requires `mcp:snapshot:read`. The standalone snapshot flag supplies both the registration and the extra grant. |
| `snapshot_unavailable` | Read `details.reason`. `no_source` indicates a missing or disabled preview source, `no_frame` indicates an empty JPEG slot, and `constraints_unsupported` indicates a request the configured source cannot satisfy. `timing_unavailable` includes the built-in GPU JPEG preview branch, which lacks the required acquisition timing for MCP. |
| `snapshot_stale` or `request_timeout` | With a zero wait, an old JPEG yields `snapshot_stale`. Check frame publication and retry after a fresh frame. A positive wait can end in `request_timeout` if no qualifying image arrives within the deadline. |
| `payload_too_large` | The current JPEG exceeded a byte budget. Use a source configured for a smaller image or lower JPEG quality if available. The standalone command uses a fixed source. |

## Workstation checks and compatibility

On a POSIX workstation, verify CLI and example options and run the synthetic
stdio checks from the repository root.

```bash
uv sync --frozen --extra preview --extra mcp --group dev
.venv/bin/imx-camera mcp --help
.venv/bin/python examples/mcp_local_observer.py --help
.venv/bin/python -m pytest tests/integration/test_mcp_stdio.py \
  tests/integration/test_mcp_camera_tools.py
```

The installed CLI exchanged and decoded a physical CPU JPEG on Jetson Orin
Nano Super with IMX219-77, JetPack 6.2.3 / L4T 36.5.2, and CPython 3.10.12.
Python MCP 2.3.0 and Go MCP SDK 1.8.0 both passed on that setup. Workstation
results cover synthetic capture and separate client interoperability checks.
[Physical Jetson results](mcp/jetson-validation.md) ·
[Workstation and client compatibility](adr/ADR-mcp-local-sdk-and-transport.md#workstation-interoperability-evidence)

## Serve TensorRT and production preview from one Jetson camera

The [embedded inference example](../examples/mcp_inference_app.py) runs one
`GpuCamera`, one TensorRT worker and one production preview server. A trusted
local MCP client launches the application and keeps its stdio connection open.
The browser connects separately to the loopback preview listener.

### Prepare the model and runtime on Jetson

Follow the [Jetson prerequisites](GPU_CAMERA_YOLO_GUIDE.md#3-create-the-project-environment)
for JetPack, PyGObject, GStreamer plugins and the CUDA bridge. From the checkout
on the Jetson, use its system Python and install the locked extras.

```bash
uv venv --python /usr/bin/python3 --system-site-packages --allow-existing .venv
uv sync --frozen --no-dev --extra mcp --extra production-preview --extra tensorrt-build --extra model-security
.venv/bin/imx-camera-build-interop --cuda-architecture 87
```

Supply a trusted ONNX model with one TensorRT-compatible image input, batch 1,
three RGB channels in NCHW order, and FP32 inputs scaled by 1/255 after stretch
resizing. The default input shape is `1×3×640×640`. Set `--input-size HEIGHT WIDTH`
and optionally `--input-name NAME` to match your model. The example builds
with min/opt/max all set to that shape, which works for fixed inputs and pins
compatible dynamic inputs to a single shape. Outputs must have concrete shapes
at inference time. The demo publishes their descriptors and leaves
interpretation to the application. Supply an application-approved public
`--model-id`. TensorRT loads or builds its executable cache on the target in
`--cache-dir` (default `.cache/mcp-inference`). Use a cache directory owned by
the operator and keep the model and engine files outside version control.

Pass `--public-key /path/to/trusted-key.pem` to verify the model before capture.
For `model.onnx`, place its signed `model.manifest.json` and
`model.manifest.sig` alongside it. Alternatively, use
`--allow-unsigned-model` for an operator-supplied, trusted local demo model.
[Signed models and cache policy](../imx_camera_toolkit/_internal/inference/README.md#engine-cache-safety)

Prepare the engine **before starting the MCP client**. On Jetson, run this
command from the checkout with the same account, model, input name, shape,
precision, trust policy and absolute cache path as the client. This example
uses a trusted unsigned fixture. For signed deployments replace
`--allow-unsigned-model` with `--public-key /absolute/path/to/key.pem` in
both launches.

```bash
timeout --kill-after=10s 1200s .venv/bin/python examples/mcp_inference_app.py \
  /absolute/models/model.onnx --model-id demo-model --allow-unsigned-model \
  --cache-dir /absolute/private/mcp-inference --prepare-only
```

Continue only after exit 0. Setup verifies the model, builds or reuses the
engine, checks its bindings and closes CUDA resources without opening Argus
or a listener. Check stderr for `prepared cache_hit=False` on a build or
`True` on reuse. Preserve diagnostics on timeout or failure before retrying.
The stdio launch verifies the model again and requires a usable cached engine.
If the cache is missing, incompatible or rejected, correct the reported cause
and repeat setup. A direct unprepared launch exits before capture.

### Connect a local MCP client and browser

In a trusted MCP client on the Jetson, configure the executable
`/absolute/checkout/.venv/bin/python` and the following arguments. Replace the
paths and model ID. Use a client that launches with dedicated POSIX pipes
and omit `--prepare-only` from its server arguments.

```json
[
  "/absolute/checkout/examples/mcp_inference_app.py",
  "/absolute/models/model.onnx",
  "--model-id", "demo-model",
  "--cache-dir", "/absolute/private/mcp-inference",
  "--allow-unsigned-model",
  "--enable-snapshot",
  "--sensor-id", "0",
  "--port", "8000",
  "--transport", "webrtc"
]
```

With the client connected, open `http://127.0.0.1:8000/` in a browser on
the Jetson. Select `--transport hls` for HLS, which uses a per-run temporary
directory. The application uses H.264 at 4 Mbps with a 30-frame keyframe
interval for either transport. Encoder selection is automatic and uses x264
on Orin Nano where NVENC is unavailable. The x264 conversion is isolated
to the production encoder branch. The demo HTTP listener is reserved for
trusted local use.

| MCP tool and arguments | Expected result |
| --- | --- |
| `camera_status {}` | The single primary camera reaches `ready` with backend `gpu`. |
| `camera_snapshot {"max_age_ms":2000,"wait_ms":500}` | The opted-in GPU JPEG branch currently returns `snapshot_unavailable` with reason `timing_unavailable`. |
| `inference_status {}` | `initializing` before the first result and `running` once inference succeeds, with cached health counters. |
| `inference_latest {"max_age_ms":2000}` | A fresh sample with `model_id`, `age_ms`, `sequence_domain: "raw_capture"` and `snapshot_correlation: "unknown"`. |

The payload schema `tensor-metadata/1` contains `output_count` and `outputs`.
The mapper returns up to eight descriptors with `name` (up to 128
characters), `shape` and `dtype`. For example, a model with a single scores
tensor might produce the following payload.

```json
{"output_count":1,"outputs":[{"name":"scores","shape":[1,3],"dtype":"float32"}]}
```

A call made before the first publication returns `no_inference_result`.
For a stale sample, a call with `{"max_age_ms":1}` returns
`stale_inference_result` whenever the sampled input is already more than one
millisecond old. The error details report the observed age and limit.
[Latest inference result contract](mcp/README.md#latest-inference-result)

The dedicated subprocess claims its private pipes, prepares the runner and
its CUDA stream, then starts capture once
followed by inference and preview. The named inference subscription retains
one pending latest frame. The client grants come from the launch
configuration. Observer access is always present, the worker and mapper
enable inference reads, and `--enable-snapshot` enables the snapshot scope.
Close the MCP connection to drain requests, stop the browser server and
transport, stop inference and close its runner, and finally stop capture.

The Jetson acceptance run must show active browser playback while the same
client receives a mapped result and a JPEG with verified acquisition timing.
The built-in GPU JPEG branch has independent drops and lacks matching
acquisition timestamps. This remains the blocker for receiving an MCP JPEG
in this demo. Record that result and the playback, worker and shutdown
observations in the physical release check. The [CPU observer](#run-the-example-on-jetson)
is the available path for a timed MCP JPEG.
[GPU JPEG timing decision](adr/ADR-mcp-bounded-jpeg-snapshots.md#verification)

To verify a late WebRTC join and playback during MCP calls, run the
[browser playback trial](mcp/jetson-inference-validation.md#browser-playback-during-inference).

Run the physical demo check, model parity tests, and matched performance trials
in the same Jetson session. [Jetson MCP inference validation](mcp/jetson-inference-validation.md)
