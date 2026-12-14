# Local MCP camera demo

The [README animation](../../assets/mcp-local-demo.gif) replays selected fields
from the November 25, 2026 CPU capture session at revision `0a22d91`. The
Jetson Orin Nano Super used IMX219-77 on sensor 0, JetPack 6.2.3 / L4T 36.5.2,
Python 3.10.12, and the 25 W profile. Argus mode 2 requested 1920×1080 at
30 FPS and delivered 1280×720 BGR frames. [Physical validation](jetson-validation.md)
· [Compatibility matrix](../MCP_COMPATIBILITY.md)

| In the replay | Observed in that session |
| --- | --- |
| Status | The primary CPU camera reported `ready` and `BGR_CPU`. |
| Snapshot | JPEG publication 1 was 94,689 bytes at quality 65. At response time its server-monotonic acquisition age was 38.16 ms against the requested 2,000 ms limit. |
| Shared preview | The loopback HTTP client received ten JPEGs and decoded a 1280×720 image. After the borrowed MCP host closed, the fixture's camera kept capturing, advancing from 5 to 16 captured frames before the owner stopped it. |

## Reproduce on Jetson

1. Follow the [Jetson environment setup](../MCP_GUIDE.md#set-up-on-jetson).
   Point the camera at an approved subject, such as a printed test chart.
   From the checkout root, run the [standalone observer](../../examples/mcp_local_observer.py)
   with a new filename. Open the saved file locally and compare its dimensions
   with the JSON report. Let the command exit to release sensor 0.

   ```bash
   .venv/bin/python examples/mcp_local_observer.py --sensor-id 0 --snapshot-output demo.jpg
   ```

2. For simultaneous preview, install both extras in the same Jetson environment.
   The [shared preview example](../../examples/mcp_shared_preview.py) starts one
   CPU camera, lends it to MCP and the MJPEG application, and closes both when
   the client disconnects. Use an available loopback port 8000 on the Jetson.

   ```bash
   uv sync --frozen --no-dev --extra mcp --extra preview
   ```

3. Run this client from a terminal in the checkout root. It launches the
   application with private POSIX pipes. Open `http://127.0.0.1:8000/` on the
   Jetson, move the chart and confirm the preview is updating. Press Enter in
   the terminal while the stream is playing to capture a fresh snapshot.

   ```bash
   .venv/bin/python -m examples.mcp_shared_preview
   ```

   The browser receives MJPEG over loopback HTTP. Status and the single JPEG
   travel over MCP stdio. The standalone observer and the embedded example each
   own sensor 0 for their session, so run them in sequence. Actual age, byte
   count and sequence depend on the scene and timing.

## Record the release candidate

For a short take, show the ready status, keep the moving chart visible beside
the client, then request the snapshot and point out its age and byte count.
Record only the preview and selected terminal output. Check every frame for
private subjects, usernames, paths and credentials before requesting maintainer
approval for publication. Record the checkout revision and actual camera profile
with the clip.

Reserve the inference segment for a revision that passes the
[physical inference gates](jetson-inference-validation.md). For that take,
show the application's mapped payload, its input age (`age_ms`) and runner
duration (`inference_time_ms`) beside active playback. Record the UTC time
of the observation. Caption the approved model ID, actual encoder, TensorRT and
JetPack versions and measured capture FPS from that run. The GPU JPEG branch
currently reports `timing_unavailable`; the timed snapshot above uses CPU
capture. [Inference example and transport setup](../MCP_GUIDE.md#serve-tensorrt-and-production-preview-from-one-jetson-camera)
