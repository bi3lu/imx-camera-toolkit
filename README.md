<div align="center">

<h1>
  <img
    src="https://raw.githubusercontent.com/bi3lu/imx-camera-toolkit/main/assets/imx-camera-toolkit-logo.png"
    alt="IMX Camera Toolkit logo"
    width="200"
  />
  <br>
  IMX Camera Toolkit
</h1>

<p>High-performance camera toolkit for NVIDIA Jetson</p>

<p>
  <a href="https://pypi.org/project/imx-camera-toolkit/"><img src="https://img.shields.io/pypi/v/imx-camera-toolkit?logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://developer.nvidia.com/embedded/jetson-orin"><img src="https://img.shields.io/badge/NVIDIA-Jetson%20Orin-76B900?logo=nvidia&logoColor=white" alt="NVIDIA Jetson Orin"></a>
  <a href="https://developer.nvidia.com/embedded/jetpack-sdk-623"><img src="https://img.shields.io/badge/JetPack-6.2.3-76B900" alt="JetPack 6.2.3"></a>
  <img src="https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white" alt="Python 3.10–3.12">
  <a href="https://github.com/bi3lu/imx-camera-toolkit/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
</p>

<p>
  <a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/CUDA-12.6-76B900?logo=nvidia&logoColor=white" alt="CUDA 12.6"></a>
  <a href="https://developer.nvidia.com/tensorrt"><img src="https://img.shields.io/badge/TensorRT-10.3-76B900?logo=nvidia&logoColor=white" alt="TensorRT 10.3"></a>
  <a href="https://gstreamer.freedesktop.org/"><img src="https://img.shields.io/badge/GStreamer-1.20-FF9900" alt="GStreamer 1.20"></a>
  <a href="https://github.com/bi3lu/imx-camera-toolkit/blob/main/docs/MCP_GUIDE.md"><img src="https://img.shields.io/badge/MCP-Preview-8250DF" alt="Model Context Protocol"></a>
  <a href="https://github.com/bi3lu/imx-camera-toolkit/actions/workflows/quality.yml"><img src="https://github.com/bi3lu/imx-camera-toolkit/actions/workflows/quality.yml/badge.svg?branch=main" alt="Quality"></a>
  <a href="https://github.com/bi3lu/imx-camera-toolkit/actions/workflows/codeql.yml"><img src="https://github.com/bi3lu/imx-camera-toolkit/actions/workflows/codeql.yml/badge.svg?branch=main" alt="CodeQL"></a>
</p>

</div>

---

IMX Camera Toolkit is a Python library for working with CSI-connected IMX cameras on NVIDIA Jetson. It uses Argus and GStreamer for capture, and can deliver frames to your own processing code or stream them to a browser.

There are two capture paths:

- **`Camera`** returns BGR images for OpenCV and other CPU-side code.
- **`GpuCamera`** exposes NV12/NVMM buffers for CUDA and TensorRT pipelines without converting frames to NumPy images.

Both use latest-frame delivery: if processing falls behind, old frames are skipped instead of piling up in a queue. The library also includes camera controls, diagnostics, and optional MJPEG, WebRTC, and HLS previews. It doesn't bundle inference models or tracking logic.

The optional Model Context Protocol (MCP) integration lets a local client read camera status and capabilities and request a JPEG snapshot when enabled. Install the `mcp` extra and follow the [local MCP setup and example](docs/MCP_GUIDE.md).

[![Replay of local MCP camera status, snapshot freshness and shared preview on Jetson](assets/mcp-local-demo.gif)](docs/mcp/local-demo.md)

On an IMX219-77, one CPU camera served a 1280×720 MCP snapshot aged 38.16 ms while its application also served HTTP preview. The animation replays metadata from the November 25 Jetson run. [Reproduce the demo](docs/mcp/local-demo.md) · [Tested configurations](docs/MCP_COMPATIBILITY.md)

## Hardware and requirements

The current compatibility target is an **IMX219-77 on Jetson Orin Nano**, using **JetPack 6.2.3** at 30 FPS. The documented configurations include BGR/CPU capture with 1080p input and 720p output, and NV12/NVMM GPU capture at 720p or 1080p. GPU support for IMX477 is planned, not yet supported.

You'll need:

- A compatible Jetson and CSI camera, with NVIDIA Argus and `nvarguscamerasrc` available
- Python 3.10–3.12 and [uv](https://docs.astral.sh/uv/)
- JetPack's system OpenCV (`python3-opencv`) with GStreamer support

**Keep the system OpenCV build.** Installing OpenCV from PyPI in its place can break Jetson camera capture. The virtual environment must have access to system packages.

See [camera support and sensor modes](https://github.com/bi3lu/imx-camera-toolkit/blob/main/imx_camera_toolkit/_internal/camera/README.md) for the full compatibility details and hardware validation procedure.

## Installation

The package is available on [PyPI](https://pypi.org/project/imx-camera-toolkit/). In your Jetson project, create an environment that can use the system OpenCV build, then install the toolkit:

```bash
uv venv --system-site-packages
uv add imx-camera-toolkit
```

For a local MJPEG browser preview, install the `preview` extra:

```bash
uv add "imx-camera-toolkit[preview]"
```

For WebRTC and HLS, use `production-preview` instead:

```bash
uv add "imx-camera-toolkit[production-preview]"
```

On Orin Nano, H.264 encoding requires the system GStreamer x264 plugin because NVENC isn't available. H.265 requires a Jetson with NVENC support. See the [production preview documentation](https://github.com/bi3lu/imx-camera-toolkit/blob/main/imx_camera_toolkit/_internal/production_preview/README.md) for setup details.

## Reading frames

### CPU: OpenCV / NumPy

Use `Camera` when the next step needs a regular BGR image:

```python
from imx_camera_toolkit import Camera, CameraConfig

with Camera(CameraConfig(enable_preview=False)) as camera:
    frame = camera.read(timeout=1.0)

    if frame is not None:
        print(frame.image.shape)
```

`read()` gives you the latest available frame, or `None` if nothing new arrives before the timeout. Passing `copy=False` avoids an extra CPU copy; it does not make the image a GPU buffer.

### GPU: NV12 / NVMM

Use `GpuCamera` when you want to work with the captured buffer on the GPU:

```python
from imx_camera_toolkit import GpuCamera

with GpuCamera() as camera:
    frame = camera.read(timeout=1.0)

    if frame is not None:
        buffer = frame.payload()  # Use before the next read
```

These buffers are borrowed from the capture pipeline, so don't keep one after a newer frame arrives. For work on another thread, use `subscribe_latest()` and release each subscribed GPU frame after processing. Buffer ownership is explained in the [CPU/GPU guide](https://github.com/bi3lu/imx-camera-toolkit/blob/main/docs/GPU_PATH_GUIDE.md).

## Preview and diagnostics

With the `preview` extra installed, you can check the camera and start an MJPEG preview:

```bash
uv run imx-camera diagnose --hardware
uv run imx-camera test --backend gpu --frames 30 --timeout 5
uv run imx-camera preview --backend gpu --port 8000
```

Then open [http://localhost:8000/](http://localhost:8000/) on the Jetson. The development server binds to `127.0.0.1` by default.

The preview is intended for local use. For remote or production access, use field mode with authentication and TLS; see the [deployment guide](https://github.com/bi3lu/imx-camera-toolkit/blob/main/docs/GPU_CAMERA_YOLO_GUIDE.md). Don't expose the unauthenticated development server to the internet.

## How it works

A camera instance owns the Argus/GStreamer capture pipeline. CPU and GPU consumers work with the most recent frame rather than a growing queue, so a slow model or browser client won't block capture. Preview encoding runs separately from the raw-frame processing path.

The library handles capture, camera settings, and transport. Your application remains responsible for its models, preprocessing, results, and any higher-level vision logic.

## Documentation

- [Local MCP camera observer](docs/MCP_GUIDE.md) — read camera status and save an optional JPEG on Jetson with the `mcp` extra
- [Documentation index](https://github.com/bi3lu/imx-camera-toolkit/blob/main/docs/README.md) — architecture and component references
- [CPU, GPU, and browser modes](https://github.com/bi3lu/imx-camera-toolkit/blob/main/docs/GPU_PATH_GUIDE.md) — choosing an API, buffer lifetimes, and streaming options
- [Camera hardware](https://github.com/bi3lu/imx-camera-toolkit/blob/main/imx_camera_toolkit/_internal/camera/README.md) — supported profiles, sensor modes, and validation
- [Inference integration](https://github.com/bi3lu/imx-camera-toolkit/blob/main/imx_camera_toolkit/_internal/inference/README.md) — TensorRT runner and GPU interop
- [GPU camera + YOLO deployment](https://github.com/bi3lu/imx-camera-toolkit/blob/main/docs/GPU_CAMERA_YOLO_GUIDE.md) — setup, WebRTC, TLS, and systemd

Small usage examples are in [`examples/`](https://github.com/bi3lu/imx-camera-toolkit/tree/main/examples).

## Development

To work on the library itself:

```bash
git clone https://github.com/bi3lu/imx-camera-toolkit.git
cd imx-camera-toolkit
uv venv --system-site-packages
uv sync --extra preview --group dev
```

Run formatting, static checks, and tests with:

```bash
uv run black --check .
uv run ruff check .
uv run mypy imx_camera_toolkit tests
uv run pytest tests/unit tests/integration -m "not hardware and not benchmark"
```

Hardware tests and benchmarks are separate from the regular test suite.

## Contributing

Contributions are welcome! Whether you are fixing bugs, improving
documentation, adding features, or validating new hardware configurations,
please read our project guidelines before submitting changes.

- [Contributing guidelines](CONTRIBUTING.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)
- [Security Policy](SECURITY.md)
- [Project Governance](GOVERNANCE.md)
- [Contributors](CONTRIBUTORS.md)
- [Getting Support](SUPPORT.md)

All external pull requests should target the `develop` branch.

## Support

If you find this project useful, consider supporting its development
by starring the repository or buying me a coffee.

<a href="https://buymeacoffee.com/bi3lu">
  <img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-FFDD00?logo=buymeacoffee&logoColor=black" alt="Buy Me a Coffee">
</a>

## License

[MIT](https://github.com/bi3lu/imx-camera-toolkit/blob/main/LICENSE) © 2026 Jakub Bielecki.
