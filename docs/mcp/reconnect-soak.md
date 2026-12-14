# Local MCP reconnect and capture recovery

## Workstation

From the repository root, exercise repeated stdio sessions, stalled inference
mapping and the capture retry budget with the locked SDK installed.

```bash
uv run --frozen --extra preview --extra mcp --group dev pytest --no-cov \
  tests/integration/test_mcp_stdio.py tests/unit/test_mcp_inference_serialization.py \
  tests/unit/test_camera_recovery.py
```

The repeated-session check launches three fresh servers. Each client discovers
the tools, receives a stale snapshot error, fills both snapshot slots, checks
status, cancels a pending read and acquires its slot again. EOF must drain both
remaining requests, stop capture once and exit successfully before relaunch.

## Jetson release run

Reserve the CSI sensor for the full run. Use the candidate checkout and
JetPack's system Python with GStreamer, PyGObject, OpenCV and `tegrastats`.
Set the actual sensor, Argus ID and cooling conditions before starting.

```bash
uv venv --python /usr/bin/python3 --system-site-packages --allow-existing .venv
uv sync --frozen --extra preview --extra mcp --group dev
export IMX_MCP_RECONNECT_HARDWARE=1 IMX_CAMERA_SENSOR=IMX219 IMX_CAMERA_SENSOR_ID=0
export IMX_MCP_COOLING='Record fan policy, ambient conditions and background load'
export IMX_MCP_EVIDENCE_DIR="$(mktemp -d)"
export IMX_MCP_SOAK_SECONDS=3600
uv run --no-sync pytest -v --no-cov \
  tests/hardware/test_mcp_inference_jetson.py::test_local_camera_reconnect_soak
```

The CPU profile requests 1080p30 capture and 720p JPEG output. A 30-second
warmup and two 60-second controls bracket six fresh stdio sessions sharing
3600–7200 seconds of measured load. Each reconnect must discover tools and
reach camera readiness within 15 seconds. The client then triggers a single
capture-loop exception. The physical backend must reopen and deliver a newer
JPEG and a successful MCP snapshot within another 15 seconds. Each session
then requests five status reports and one snapshot per second until EOF.

Keep the following provisional limits with the candidate before measuring.
Capture must sustain 27 FPS, JPEG publication must progress, and no additional
recovery may occur during measurement. Each tool must complete at least 90%
of the offered load with successful responses and p95 latency at most 100 ms
for status and 1000 ms for snapshots. Allow up to 32 MiB median RSS growth and
two additional descriptors between the first and last five-minute server
windows. Compare client resources after cleanup against the first loaded
session using the same RSS and descriptor allowances and zero extra threads.

Archive the entire `reconnect/` directory. Its summary records completed cycles,
cleanup and failures. Per-window files contain tool outcomes and timings,
server RSS, descriptors, thread counts, thermal readings, CPU/GPU utilization
and capture/drop counters. Inspect trends across all six cycles and compare
both control windows before signing off. For inference claims also run the
[TensorRT soak](jetson-inference-validation.md). Remote deployments require
separate reconnect and authorization evidence against the actual issuer and
TLS ingress under the [remote release gates](remote-security-review.md).
