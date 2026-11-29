"""Opt-in TensorRT/ONNX Runtime parity on one physical NVMM frame."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from imx_camera_toolkit import FrameFormat, GpuFrame, MemoryType
from imx_camera_toolkit._internal.camera.backends import GpuGStreamerCaptureBackend
from imx_camera_toolkit._internal.camera.pipeline import build_gpu_gstreamer_pipeline
from imx_camera_toolkit._internal.inference.interop import NativeCudaInterop
from imx_camera_toolkit.inference import FrameSpec, ShapeProfile, TensorRTRunner
from tests.hardware.mcp_inference_benchmark_app import (
    make_runner,
    model_digest,
    model_shape,
)

np = pytest.importorskip("numpy")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
TensorProto = onnx.TensorProto
helper = onnx.helper

pytestmark = [pytest.mark.integration, pytest.mark.hardware]

if os.environ.get("IMX_TENSORRT_INTEGRATION") != "1":
    pytest.skip(
        "set IMX_TENSORRT_INTEGRATION=1 on a JetPack camera host",
        allow_module_level=True,
    )


def _write_dynamic_box_model(path: Path) -> None:
    """Create a tiny model whose box coordinates depend on input pixels."""
    image = helper.make_tensor_value_info(
        "input",
        TensorProto.FLOAT,
        [1, 3, "height", "width"],
    )
    boxes = helper.make_tensor_value_info(
        "boxes",
        TensorProto.FLOAT,
        [1, 1, 4],
    )
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [1, 1], [0.0])
    output_shape = helper.make_tensor(
        "output_shape",
        TensorProto.INT64,
        [3],
        [1, 1, 4],
    )
    graph = helper.make_graph(
        [
            helper.make_node(
                "ReduceMean",
                ["input"],
                ["channel_means"],
                axes=[2, 3],
                keepdims=0,
            ),
            helper.make_node(
                "Concat",
                ["channel_means", "zero"],
                ["flat_boxes"],
                axis=1,
            ),
            helper.make_node(
                "Reshape",
                ["flat_boxes", "output_shape"],
                ["boxes"],
            ),
        ],
        "dynamic-box-reference",
        [image],
        [boxes],
        [zero, output_shape],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 9
    onnx.save(model, path)


def _reference_input(
    interop: NativeCudaInterop, frame: GpuFrame, height: int, width: int
) -> Any:
    """Read back only the prepared model tensor for ONNX Runtime verification."""
    with interop.activate():
        stream = interop.create_stream()
        device = interop.allocate(1 * 3 * height * width * 4)
        surface = interop.import_frame(frame)
        interop.preprocess_nv12(
            surface,
            device,
            width=width,
            height=height,
            channel_order="RGB",
            scale=1.0 / 255.0,
            mean=(0.0, 0.0, 0.0),
            standard_deviation=(1.0, 1.0, 1.0),
            stream=stream,
        )
        copied = device.copy_to_host(stream)
        del surface, device, stream
    return np.frombuffer(copied, dtype=np.float32).reshape(1, 3, height, width)


def test_tensorrt_and_onnx_runtime_boxes_match_for_one_nvmm_frame(
    tmp_path: Path,
) -> None:
    """Compare generic boxes after identical NV12 CUDA preprocessing."""
    model_path = tmp_path / "dynamic_boxes.onnx"
    _write_dynamic_box_model(model_path)
    pipeline = build_gpu_gstreamer_pipeline(
        capture_width=1280,
        capture_height=720,
        output_width=1280,
        output_height=720,
        framerate=30,
        sensor_id=int(os.getenv("IMX_CAMERA_SENSOR_ID", "0")),
    )
    backend = GpuGStreamerCaptureBackend(
        pipeline,
        1280,
        720,
        enable_preview=False,
    )
    interop = NativeCudaInterop()
    shape_profile = ShapeProfile(
        minimum=(1, 3, 32, 32),
        optimum=(1, 3, 64, 64),
        maximum=(1, 3, 96, 96),
    )
    runner = TensorRTRunner(
        model_path,
        cache_dir=tmp_path / "engines",
        shape_profile=shape_profile,
        inference_shape=(1, 3, 64, 64),
        interop=interop,
    )
    cached_runner: TensorRTRunner | None = None

    backend.open()

    try:
        success, frame = backend.read()
        assert success and frame is not None

        host_input = _reference_input(interop, frame, 64, 64)

        session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        expected_boxes = session.run(["boxes"], {"input": host_input})[0]

        runner.prepare(
            FrameSpec(
                width=1280,
                height=720,
                format=FrameFormat.NV12_NVMM,
                memory_type=MemoryType.NVMM,
            )
        )
        result = runner.infer(frame)
        actual_boxes = np.asarray(
            next(output.data for output in result.outputs if output.name == "boxes")
        )

        np.testing.assert_allclose(actual_boxes, expected_boxes, rtol=1e-3, atol=1e-3)
        assert result.inference_time_ns > 0
        assert result.metadata["cuda_stream"] != 0
        preprocessing = result.metadata["preprocessing"]
        assert preprocessing == {
            "source": "NV12_NVMM",
            "layout": "NCHW",
            "channel_order": "RGB",
            "scale": 1.0 / 255.0,
            "padding_value": [114.0, 114.0, 114.0],
            "transform": {
                "resize_mode": "stretch",
                "scale": [0.05, 64.0 / 720.0],
                "pad_x": 0,
                "pad_y": 0,
                "source_shape": [720, 1280],
                "model_shape": [64, 64],
            },
        }

        runner.close()
        cached_runner = TensorRTRunner(
            model_path,
            cache_dir=tmp_path / "engines",
            shape_profile=shape_profile,
            inference_shape=(1, 3, 64, 64),
            interop=interop,
        )
        cached_runner.prepare(FrameSpec.from_gpu_frame(frame))
        assert cached_runner.cache_hit is True

    finally:
        if cached_runner is not None:
            cached_runner.close()
        runner.close()
        backend.close()


def test_operator_model_outputs_match_onnx_runtime(tmp_path: Path) -> None:
    """Compare every named output of the benchmark model on one NVMM input."""
    if os.getenv("IMX_MCP_INFERENCE_HARDWARE") != "1":
        pytest.skip("set IMX_MCP_INFERENCE_HARDWARE=1 to compare the operator model")

    model = Path(os.environ["IMX_TENSORRT_ONNX"]).resolve(strict=True)
    evidence = Path(os.environ["IMX_MCP_EVIDENCE_DIR"]).resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    precision = os.getenv("IMX_MCP_PRECISION", "fp16")
    default_tolerance = "0.02" if precision == "fp16" else "0.001"
    rtol = float(os.getenv("IMX_MCP_PARITY_RTOL", default_tolerance))
    atol = float(os.getenv("IMX_MCP_PARITY_ATOL", default_tolerance))
    assert 0 <= rtol < 1 and 0 <= atol < 1

    _, _, height, width = model_shape()
    runner = make_runner(model, tmp_path / "operator-parity-engines")
    pipeline = build_gpu_gstreamer_pipeline(
        capture_width=1920,
        capture_height=1080,
        output_width=1280,
        output_height=720,
        framerate=30,
        sensor_id=int(os.getenv("IMX_CAMERA_SENSOR_ID", "0")),
    )
    backend = GpuGStreamerCaptureBackend(pipeline, 1280, 720, enable_preview=False)
    interop = NativeCudaInterop()
    spec = FrameSpec(1280, 720, FrameFormat.NV12_NVMM, MemoryType.NVMM)
    try:
        runner.prepare(spec)
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        (model_input,) = session.get_inputs()
        assert model_input.type == "tensor(float)"
        backend.open()
        success, frame = backend.read()
        assert success and frame is not None
        reference = _reference_input(interop, frame, height, width)
        names = [output.name for output in session.get_outputs()]
        expected = dict(
            zip(names, session.run(names, {model_input.name: reference}), strict=True)
        )
        actual = {
            output.name: np.asarray(output.data)
            for output in runner.infer(frame).outputs
        }
    finally:
        runner.close()
        backend.close()

    observations = []
    for name in sorted(expected.keys() | actual.keys()):
        row: dict[str, object] = {"name": name, "passed": False}
        observations.append(row)
        if name not in actual or name not in expected:
            continue
        got, want = actual[name], expected[name]
        row.update(
            {"tensorrt_shape": list(got.shape), "onnxruntime_shape": list(want.shape)}
        )
        if got.shape != want.shape or not got.size:
            continue
        if np.all(np.isfinite(got)) and np.all(np.isfinite(want)):
            row["max_abs_error"] = float(np.max(np.abs(got.astype(np.float64) - want)))
            row["passed"] = bool(np.allclose(got, want, rtol=rtol, atol=atol))

    (evidence / "operator-parity.json").write_text(
        json.dumps(
            {
                "precision": precision,
                "model_sha256": model_digest(model),
                "input_shape": model_shape(),
                "rtol": rtol,
                "atol": atol,
                "onnxruntime": ort.__version__,
                "outputs": observations,
            },
            indent=2,
            allow_nan=False,
        )
    )
    assert observations and all(row["passed"] for row in observations)
