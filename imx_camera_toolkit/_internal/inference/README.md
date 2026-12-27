# GPU inference integration

The inference package defines a model-agnostic boundary between camera capture
and optional GPU consumers. Core camera APIs do not depend on TensorRT, ONNX,
YOLO, or a particular output schema.

## Public contract

`InferenceRunner` has three operations:

```python
runner.prepare(frame_spec)
result = runner.infer(gpu_frame)
runner.close()
```

`InferenceResult` contains the input sequence, monotonic input-frame timestamp,
optional hardware capture timestamp, elapsed inference time, named
`TensorOutput` values, immutable metadata, and optional opaque overlays
supplied by the application. It does not define boxes, classes, masks, NMS, or
YOLO-specific fields. The monotonic timestamp lets a preview or UI calculate
the age of the result without guessing which frame was evaluated.

## JetPack 6.2.3 interoperability

The selected interop path is:

```text
Gst.Buffer (NV12/NVMM)
  -> NvBufSurface (NVBUF_MEM_SURFACE_ARRAY)
  -> EGLImage
  -> CUDA CUeglFrame
  -> NV12-to-NCHW CUDA kernel
  -> TensorRT input binding on the same cudaStream_t
```

The pybind11 extension obtains the boxed `Gst.Buffer` through the official
PyGObject C API, retains it for the synchronous `infer()` call, and maps only
the small GStreamer descriptor needed to locate `NvBufSurface`. It never maps
the NV12 pixel planes to a CPU address. `NvBufSurfaceMapEglImage` and CUDA EGL
registration expose those planes directly to the preprocessing kernel.

The kernel performs resize, NV12 color conversion, channel ordering,
normalization, and NCHW layout directly into runner-owned CUDA memory. There is
no BGR image, NumPy camera input, host upload, or implicit CPU fallback.

The interop runtime retains device 0's primary CUDA context rather than
creating a separate driver context. `prepare()`, `infer()`, and `close()` push
that context for the calling thread for their complete GPU-resource scope.
This is required because engines are normally prepared on the application
thread, inference runs on an `InferenceConsumer` worker, and cleanup may run on
either thread. Native streams, allocations, and imported NVMM surfaces retain
the same context owner until their own cleanup completes.

## Installation and native build

TensorRT, CUDA, and a compatible NumPy must come from the target JetPack
installation. They are not installed from PyPI because engine, runtime, OpenCV,
and NumPy compatibility is platform specific. Install only the native-extension
build dependency with:

```bash
uv sync --extra tensorrt-build
```

The legacy `tensorrt` extra remains an alias for the same build dependency.
Applications that verify signed model manifests can independently install
`--extra model-security`. The `tensorrt-test` extra is intended for isolated
test environments and permits NumPy 1.21 or newer.

The native module additionally needs JetPack's Multimedia API and development
headers:

```bash
sudo apt-get install python-gi-dev libgstreamer1.0-dev \
  libgstreamer-plugins-base1.0-dev cmake ninja-build
uv run imx-camera-build-interop
```

The default CUDA architecture is `87` for Jetson Orin. Override it when
building for another Jetson GPU:

```bash
uv run imx-camera-build-interop --cuda-architecture 72
```

## TensorRT runner

`TensorRTRunner` parses ONNX with TensorRT, builds FP16 or FP32 explicit-batch
engines, binds all outputs by tensor name, and supports a true dynamic
`ShapeProfile` rather than assuming 640×640:

```python
from pathlib import Path

from imx_camera_toolkit import FrameFormat, GpuCamera, MemoryType
from imx_camera_toolkit.inference import FrameSpec, ShapeProfile, TensorRTRunner

runner = TensorRTRunner(
    "detector.onnx",
    cache_dir=Path(".cache/tensorrt"),
    precision="fp16",
    shape_profile=ShapeProfile(
        minimum=(1, 3, 320, 320),
        optimum=(1, 3, 640, 640),
        maximum=(1, 3, 1280, 1280),
    ),
    inference_shape=(1, 3, 640, 640),
    resize_mode="letterbox",
    padding_value=(114, 114, 114),
)

frame_spec = FrameSpec(
    width=1280,
    height=720,
    format=FrameFormat.NV12_NVMM,
    memory_type=MemoryType.NVMM,
)
runner.prepare(frame_spec)

with GpuCamera() as camera:
    frame = camera.read(timeout=2.0)
    if frame is not None:
        result = runner.infer(frame)
        camera.record_stage_latency("inference", result.inference_time_ns)

runner.close()
```

Prepare before opening Argus when an engine may need to be built. TensorRT
engine compilation is synchronous and cannot be interrupted; holding a borrowed
NVMM frame during a multi-minute build unnecessarily delays both capture and
shutdown. Build logging reports cache misses, ONNX parsing, FP16/FP32 build
start and elapsed time, cache storage, and cached-engine deserialization.

`resize_mode="letterbox"` preserves the source aspect ratio and fills centered
padding with `padding_value`. Every result includes `preprocessing.transform`
with `scale`, `pad_x`, `pad_y`, `source_shape`, and `model_shape`, and the same
data is available as `runner.resize_transform`. The default `stretch` mode
retains the previous behavior.

With the default `input_name=None`, the runner selects the model's only ONNX
input regardless of its name. Pass an explicit `input_name` for models with
multiple inputs; ambiguous automatic selection raises a configuration error.

For live operation, prefer the asynchronous latest-frame adapter over polling
`read()`. It provides one input slot and one worker per expensive consumer, so
model throughput cannot accumulate a capture backlog:

```python
from imx_camera_toolkit import FrameFormat, GpuCamera, MemoryType
from imx_camera_toolkit.consumers import InferenceConsumer
from imx_camera_toolkit.inference import FrameSpec

frame_spec = FrameSpec(1280, 720, FrameFormat.NV12_NVMM, MemoryType.NVMM)
runner.prepare(frame_spec)

with GpuCamera() as camera:
    with InferenceConsumer(
        camera.subscribe_latest("primary-inference"),
        runner,
        prepared_spec=frame_spec,
    ) as inference:
        result = inference.latest_result
```

Create a separate `TensorRTRunner` for each independent inference consumer.
Each runner owns its CUDA stream, while each `InferenceConsumer` owns its worker
thread. The runner activates its retained primary CUDA context on that worker;
applications must not move `prepare()` into the worker as a context workaround.
Slow consumers overwrite only their own unread slot and automatically
contribute named drop counters to camera health metrics.

`InferenceConsumer` also discovers `runner.prepared_frame_spec`, so the explicit
`prepared_spec` is optional for `TensorRTRunner`. Its `health()` mapping reports
worker state, successful/failed/dropped counts, the latest error, inference
time, and named output shapes. `stop(timeout=...)` cannot interrupt a TensorRT
builder or an active handler; a cleanup timeout is logged without masking an
exception already propagating from a context-manager body.

The reference runner supports one float32 NCHW image input and arbitrary named
output tensors. Model-specific decoding, NMS, labels, masks, and overlays stay
in the consuming application.

## Engine cache safety

Each `.engine` has an adjacent JSON metadata file containing:

- SHA-256 of the ONNX file;
- TensorRT version;
- CUDA compute capability;
- FP16/FP32 precision and any explicit TF32 disable policy;
- input tensor name;
- complete dynamic min/opt/max shape profile.
- SHA-256 of the serialized engine itself.

Default builds keep schema 2. Pass `disable_tf32=True` to `TensorRTRunner`
to clear the TF32 builder flag and verify readback. This uses schema 3 for
FP32 or schema 4 for FP16. Both require `disable_tf32: true`. FP16 remains
enabled in the latter profile. Use separate cache directories for comparisons.
With FP16 selected, `IMX_MCP_COMPARE_FP16_TF32=1` adds a cold diagnostic
arm to the operator parity test. Inspect its JSON separately. Its outcome
does not qualify the default cold and cached engines.

The runner deserializes a cache entry only when every field matches. Missing,
corrupt, empty, or incompatible entries cause an ONNX rebuild and atomic local
replacement. Engine files must not be copied between Jetsons or TensorRT
versions without this validation.

For a time-limited startup, prepare once with the default build policy, close
that runner, then set `require_cached_engine=True` on the serving runner.
This preserves signature and compatibility checks. A miss or rejected engine
raises `EngineBuildError` without starting a build. Repeat the original setup
to repair the cache. See the [two-phase MCP launch](../../../docs/MCP_GUIDE.md#prepare-the-model-and-runtime-on-jetson).

Cache directories must be owned by root or the process and use `0700`/`0750`;
engine and metadata files use `0600`/`0640`. Symlinks, unexpected ownership,
permissions, metadata, or engine digests make the entry untrusted and cause a
rebuild. The engine remains a disposable local artifact rather than a model
trust anchor.

For deployed models, set `require_signed_model=True` and provide an Ed25519 PEM
`public_key_path`. The runner verifies `model.manifest.sig` over the exact bytes
of `model.manifest.json`, checks the manifest SHA-256 against `model.onnx`, and
requires the discovered input/output tensor names to match the signed contract.
The schema-versioned manifest contains `model_sha256`, `model_version`,
`inputs`, and `outputs`. Model, manifest, signature, and trust anchor must be
root/process-owned regular files that are not group/world writable.

## Parity validation

The opt-in integration test preprocesses one retained IMX camera frame through
the CUDA interop layer, evaluates the same dynamic ONNX graph with ONNX Runtime
and TensorRT FP16, and checks channel means, concatenation and the final
`boxes` reshape in graph order. The first failing stage identifies where the
generated graph diverges. For operator models verify
[FP16 cold and cached parity](../../../docs/mcp/jetson-inference-validation.md#qualify-fp16-on-jetson)
and use the separate
[FP32 comparison](../../../docs/mcp/jetson-inference-validation.md#diagnose-fp32-parity-on-jetson).

```bash
uv sync --extra preview --extra tensorrt-test
uv run --no-sync imx-camera-build-interop
IMX_TENSORRT_INTEGRATION=1 \
  uv run --no-sync pytest tests/integration/test_tensorrt_onnx_parity.py
```

ONNX Runtime is a test-only reference and is not used by `TensorRTRunner`.

## Jetson native teardown diagnostics

Run from the repository root using the Jetson parity test environment, with
the CSI camera available exclusively. Build the hardened Release module using
the normal build procedure. Build a second module outside the package tree,
using the same Python environment and CUDA architecture. For Orin Nano:

```bash
cmake -S native -B "$RUN/san" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=87 \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" -DIMX_CAMERA_ENABLE_SANITIZERS=ON
cmake --build "$RUN/san" --verbose
IMX_CAMERA_SENSOR=IMX219 IMX_CAMERA_SENSOR_ID=0 bash tests/hardware/native_teardown.sh \
  "$RUN"/san/_cuda_interop*.so "$HARDENED_MODULE" "$RUN/teardown"
```

Set `RUN` to an existing evidence directory and `HARDENED_MODULE` to the
absolute path of the normal extension. Use a fresh output directory per run.
Retain both build logs and CMake caches. The driver records library identities,
loader link maps, combined stdout/stderr, pytest JUnit and exit statuses.
The driver checks distinct module hashes before probing and verifies them again
afterwards. Both modules need a non-executable stack. The Release control also
needs GNU_RELRO and immediate binding. Keep raw traces and stack paths private.
The driver preloads ASan before libstdc++ so C++ exception interception is available at
ONNX Runtime import. Each case gets a fresh interpreter and a 180-second
deadline. The hardened control runs without sanitizer preloads. Inspect the
main Python PID's link map order in `*.loader.<pid>`. Constructor order can
differ from library lookup order. Missing traces or sanitizer diagnostics fail
the driver even when all seven rows in `status.tsv` show zero.

Compare `import-stacks.tsv` with the original LeakSanitizer summaries. It groups
direct and indirect leaked bytes by stack, stripping instruction addresses and
preserving module offsets. Positive deltas include changes in interpreter and
dependency initialization. Use them for investigation only. Always retain the
full baseline and repeat with a fresh evidence directory after an approved
runtime change.

The earlier parity assertions passed before ASan reported a malloc/delete
mismatch in process exit handlers. The allocation stack entered
`fnet::String::String` during GStreamer plugin loading. The bridge owns a
GstBuffer reference and its descriptor mapping. It destroys CUDA surface
objects, unregisters the CUDA graphics resource, unmaps EGL, then unmaps and
unrefs the buffer. The same cleanup runs on partial construction, including
failure to create the first CUDA surface. The archived trace does not identify
a bridge allocation.

To reproduce the exit-handler failure independently on Jetson, use the same
Python executable and compiler as the matrix in a clean shell. Capture stderr
and the actual exit status.

```bash
asan=$(realpath -e "$(gcc -print-file-name=libasan.so)")
cpp=$(realpath -e "$(gcc -print-file-name=libstdc++.so)")
timeout -k 10s 180s env -u LSAN_OPTIONS LD_PRELOAD="$asan:$cpp" \
  ASAN_OPTIONS=detect_leaks=1:alloc_dealloc_mismatch=1:halt_on_error=1:symbolize=1 \
  "${PYTHON:-python}" -c 'import ctypes; lib = ctypes.CDLL("/usr/lib/aarch64-linux-gnu/nvidia/libnvfnet.so")'
```

Include the board, L4T, compiler, Python, runtime versions and library hashes
from `environment.txt` with the redacted allocation and release stacks when
requesting platform review. Keep JetPack libraries intact until a supported
update is approved.

Compare the bare interpreter, ONNX import, bridge import, direct vendor
library load, and physical capture/close with the two parity runs. A matching
stack in the vendor-only process isolates that failure from toolkit capture.
Require all seven clean exits and a successful sensor reopen. Record any
dependency failure as FAIL and request a written release-owner disposition.
A disposition does not turn a failing measurement into a pass. Record
package versions and repeat the matrix after any dependency change. Use the
normal binary for timings.
