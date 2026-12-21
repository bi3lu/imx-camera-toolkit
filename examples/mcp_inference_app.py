"""Serve one Jetson GPU camera, TensorRT worker, and local preview over MCP stdio."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import socket
import sys
from collections.abc import AsyncIterator, Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns

import uvicorn
from anyio import create_task_group, fail_after
from fastapi import FastAPI

from imx_camera_toolkit.camera import (
    CameraConfig,
    FrameFormat,
    GpuCamera,
    MemoryType,
    VideoEncoderConfig,
)
from imx_camera_toolkit.consumers import InferenceConsumer
from imx_camera_toolkit.inference import (
    FrameSpec,
    InferenceResult,
    ShapeProfile,
    TensorRTRunner,
)
from imx_camera_toolkit.mcp import (
    InferencePayloadSerializer,
    JSONValue,
    serve_local_stdio,
)
from imx_camera_toolkit.production_preview import (
    PreviewTransport,
    ProductionPreviewConfig,
    ProductionPreviewServer,
    create_production_preview_app,
)


def map_tensor_metadata(result: InferenceResult) -> dict[str, JSONValue]:
    """Project up to eight tensor descriptors without reading tensor values."""
    return {
        "output_count": len(result.outputs),
        "outputs": [
            {
                "name": output.name[:128],
                "shape": list(output.shape),
                "dtype": output.dtype,
            }
            for output in result.outputs[:8]
        ],
    }


class _PreviewHTTPServer(uvicorn.Server):
    """Leave process signals under the stdio application's control."""

    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        """Run without replacing the subprocess signal handlers."""
        yield


@asynccontextmanager
async def _http_preview(app: FastAPI, listener: socket.socket) -> AsyncIterator[None]:
    """Run the loopback listener until MCP disconnects or preview fails."""
    server = _PreviewHTTPServer(
        uvicorn.Config(app, proxy_headers=False, timeout_graceful_shutdown=2)
    )

    async def serve() -> None:
        """Propagate unexpected preview shutdown to the owning task."""
        await server.serve(sockets=[listener])
        if not server.should_exit:
            raise RuntimeError("Production preview exited unexpectedly")

    async with create_task_group() as tasks:
        tasks.start_soon(serve)
        try:
            with fail_after(5):
                while not server.started:
                    await asyncio.sleep(0.01)
            yield
        finally:
            server.should_exit = True


def main() -> None:
    """Validate the local launch profile and serve the application until EOF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="operator-supplied ONNX model")
    parser.add_argument("--model-id", required=True, help="public model identifier")
    trust = parser.add_mutually_exclusive_group(required=True)
    trust.add_argument("--public-key", type=Path, help="verify the signed ONNX model")
    trust.add_argument("--allow-unsigned-model", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/mcp-inference"))
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="verify and prepare the engine before launching the MCP client",
    )
    parser.add_argument("--input-name")
    parser.add_argument(
        "--input-size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        default=(640, 640),
    )
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--sensor-id", type=int, default=0)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--transport", choices=("webrtc", "hls"), default="webrtc")
    parser.add_argument("--enable-snapshot", action="store_true")
    args = parser.parse_args()

    if not args.model.is_file() or args.model.suffix.lower() != ".onnx":
        parser.error("model must be an ONNX file")
    if args.public_key is not None and not args.public_key.is_file():
        parser.error("--public-key must point to a file")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    try:
        shape = (1, 3, *args.input_size)
        runner = TensorRTRunner(
            args.model,
            cache_dir=args.cache_dir,
            input_name=args.input_name,
            shape_profile=ShapeProfile(shape, shape, shape),
            precision=args.precision,
            require_cached_engine=not args.prepare_only,
            require_signed_model=args.public_key is not None,
            public_key_path=args.public_key,
        )
        serializer = InferencePayloadSerializer(
            source_id="mcp-demo-worker",
            model_id=args.model_id,
            payload_schema="tensor-metadata/1",
            mapper=map_tensor_metadata,
        )
        config = CameraConfig(
            sensor_id=args.sensor_id, enable_preview=args.enable_snapshot
        )
    except ValueError as error:
        parser.error(str(error))

    frame_spec = FrameSpec(
        width=config.output_width,
        height=config.output_height,
        format=FrameFormat.NV12_NVMM,
        memory_type=MemoryType.NVMM,
    )
    logging.basicConfig(stream=sys.stderr)
    logging.getLogger("imx_camera_toolkit").setLevel(logging.INFO)
    if args.prepare_only:
        # Native TensorRT diagnostics can bypass Python stream redirection.
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        with runner:
            runner.prepare(frame_spec)
            print(f"prepared cache_hit={runner.cache_hit}", file=sys.stderr)
        return

    camera = GpuCamera(config, video_config=VideoEncoderConfig())
    inference = InferenceConsumer(
        camera.subscribe_latest("mcp-demo-inference"), runner, prepared_spec=frame_spec
    )

    @asynccontextmanager
    async def lifespan() -> AsyncIterator[None]:
        """Prepare the runner, then start one capture and its consumers."""
        with ExitStack() as resources:
            resources.callback(camera.stop)
            resources.callback(inference.stop)
            try:
                runner.prepare(frame_spec)
            except Exception:
                print(
                    "Check model trust and run --prepare-only with the same arguments before MCP launch.",
                    file=sys.stderr,
                )
                raise
            listener = resources.enter_context(socket.socket())
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", args.port))
            transport = PreviewTransport(args.transport)
            directory = (
                Path(resources.enter_context(TemporaryDirectory(prefix="imx-mcp-hls-")))
                if transport is PreviewTransport.HLS
                else None
            )
            preview = ProductionPreviewServer(
                camera,
                ProductionPreviewConfig(transport=transport, hls_directory=directory),
                health_providers={"inference": inference.health},
            )
            app = create_production_preview_app(preview, manage_server=False)

            started = monotonic_ns()
            try:
                camera.start()
            finally:
                print(
                    f"phase=camera_open elapsed_ns={monotonic_ns() - started}",
                    file=sys.stderr,
                )
            inference.start()
            resources.callback(preview.stop)
            preview.start()
            async with _http_preview(app, listener):
                yield

    asyncio.run(
        serve_local_stdio(
            camera,
            lifespan=lifespan(),
            enable_snapshot=args.enable_snapshot,
            inference=inference,
            inference_serializer=serializer,
            raw_capture_sequence=True,
        )
    )


if __name__ == "__main__":
    main()
