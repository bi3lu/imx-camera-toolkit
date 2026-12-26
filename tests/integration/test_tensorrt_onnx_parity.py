"""Opt-in TensorRT/ONNX Runtime parity on one physical NVMM frame."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

from imx_camera_toolkit import FrameFormat, GpuFrame, MemoryType
from imx_camera_toolkit._internal.camera.backends import GpuGStreamerCaptureBackend
from imx_camera_toolkit._internal.camera.pipeline import build_gpu_gstreamer_pipeline
from imx_camera_toolkit._internal.inference.cache import (
    EngineCacheMetadata,
    sha256_file,
)
from imx_camera_toolkit._internal.inference.interop import (
    CudaBuffer,
    CudaStream,
    NativeCudaInterop,
    NvmmSurface,
)
from imx_camera_toolkit.inference import FrameSpec, ShapeProfile, TensorRTRunner
from tests.hardware.mcp_inference_benchmark_app import (
    make_runner,
    model_digest,
    model_shape,
)
from tests.integration.parity_metrics import (
    NoTF32Runner,
    ParityRunner,
    compare_outputs,
    fp16_replay_checks,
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
    means = helper.make_tensor_value_info("channel_means", TensorProto.FLOAT, [1, 3])
    flat = helper.make_tensor_value_info("flat_boxes", TensorProto.FLOAT, [1, 4])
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
        [means, flat, boxes],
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
        stages = ["channel_means", "flat_boxes", "boxes"]
        expected = session.run(stages, {"input": host_input})

        runner.prepare(
            FrameSpec(
                width=1280,
                height=720,
                format=FrameFormat.NV12_NVMM,
                memory_type=MemoryType.NVMM,
            )
        )
        result = runner.infer(frame)
        actual = {output.name: output.data for output in result.outputs}
        assert set(actual) == set(stages)
        for stage, reference in zip(stages, expected, strict=True):
            np.testing.assert_allclose(
                actual[stage],
                reference,
                rtol=1e-3,
                atol=1e-3,
                equal_nan=False,
                err_msg=stage,
            )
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


class _ParityInterop(NativeCudaInterop):
    """Mirror the actual TensorRT input after preprocessing on its CUDA stream."""

    prepared: bytes

    def preprocess_nv12(
        self,
        surface: NvmmSurface,
        destination: CudaBuffer,
        *,
        stream: CudaStream,
        **options: Any,
    ) -> None:
        """Synchronously read the model tensor for the CPU reference runtime."""
        super().preprocess_nv12(surface, destination, stream=stream, **options)
        self.prepared = destination.copy_to_host(stream)


def _onnx_outputs(model: Path, input_name: str, reference: Any) -> dict[str, Any]:
    """Evaluate every named reference output using the prepared TensorRT input."""
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    (binding,) = session.get_inputs()
    assert binding.type == "tensor(float)" and binding.name == input_name
    names = [output.name for output in session.get_outputs()]
    return dict(zip(names, session.run(names, {binding.name: reference}), strict=True))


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

    digest = model_digest(model)
    pinned = os.getenv("IMX_MCP_PARITY_MODEL_SHA256")
    assert pinned is None or digest == pinned, "operator model digest mismatch"
    assert precision in {"fp16", "fp32"}
    diagnostic = "fp32" if precision == "fp16" else "fp16"
    pipeline = build_gpu_gstreamer_pipeline(
        capture_width=1920,
        capture_height=1080,
        output_width=1280,
        output_height=720,
        framerate=30,
        sensor_id=int(os.getenv("IMX_CAMERA_SENSOR_ID", "0")),
    )
    backend = GpuGStreamerCaptureBackend(pipeline, 1280, 720, enable_preview=False)
    spec = FrameSpec(1280, 720, FrameFormat.NV12_NVMM, MemoryType.NVMM)
    frame = None
    input_digests = []
    arms = [(precision, precision), (diagnostic, diagnostic)]
    if precision == "fp16":
        arms.insert(1, ("fp16-cached", "fp16"))
        if os.getenv("IMX_MCP_COMPARE_FP16_TF32") == "1":
            arms.insert(2, ("fp16-no-tf32", "fp16"))
    if os.getenv("IMX_MCP_COMPARE_TF32") == "1":
        arms.append(("fp32-no-tf32", "fp32"))
    cold: dict[str, Any] = {}
    cold_outputs: dict[str, Any] = {}
    passed = {}
    try:
        for label, mode in arms:
            interop = _ParityInterop()
            replay = label == "fp16-cached"
            cache = tmp_path / ("fp16" if replay else label)
            runner = make_runner(
                model,
                cache,
                precision=mode,
                interop=interop,
                runner_type=(
                    NoTF32Runner if label.endswith("-no-tf32") else ParityRunner
                ),
            )
            assert isinstance(runner, ParityRunner)
            try:
                runner.prepare(spec)
                if not replay:
                    assert not runner.cache_hit, "expected an isolated cold build"
                if frame is None:
                    backend.open()
                    success, frame = backend.read()
                    assert success and frame is not None
                result = runner.infer(frame)
                reference = np.frombuffer(interop.prepared, dtype=np.float32).reshape(
                    model_shape()
                )
                input_digests.append(hashlib.sha256(interop.prepared).hexdigest())
                input_name = result.metadata["input_name"]
                assert isinstance(input_name, str)
                expected = _onnx_outputs(model, input_name, reference)
                actual = {
                    output.name: np.asarray(output.data) for output in result.outputs
                }
                tolerance = 0.02 if mode == "fp16" else 0.001
                rel, abs_ = (
                    (rtol, atol) if mode == precision else (tolerance, tolerance)
                )
                observations = compare_outputs(actual, expected, rtol=rel, atol=abs_)
                (metadata_path,) = cache.glob("*.engine.json")
                with interop.activate():
                    bindings = runner.bindings()
                report: dict[str, Any] = {
                    "precision": mode,
                    "arm": label,
                    "builder_flags": runner.builder_flags,
                    "tf32_override": os.getenv("NVIDIA_TF32_OVERRIDE"),
                    "bindings": bindings,
                    "model_sha256": digest,
                    "input_shape": model_shape(),
                    "input_sha256": input_digests[-1],
                    "preprocessing": result.metadata["preprocessing"],
                    "engine_cache_hit": runner.cache_hit,
                    "engine": json.loads(metadata_path.read_text()),
                    "rtol": rel,
                    "atol": abs_,
                    "onnxruntime": ort.__version__,
                    "outputs": observations,
                }
                passed[label] = (
                    bool(observations)
                    and all(
                        row["passed"] and row["tensorrt_owns_data"]
                        for row in observations
                    )
                    and all(
                        not np.shares_memory(a, b)
                        for a, b in itertools.combinations(actual.values(), 2)
                    )
                )
                if label == "fp16-no-tf32":
                    flags = runner.builder_flags
                    passed[label] = (
                        passed[label]
                        and flags is not None
                        and flags["FP16"] is True
                        and flags["TF32"] is False
                        and report["engine"].get("disable_tf32") is True
                        and report["engine"]["schema_version"] == 4
                    )
                elif mode == "fp16" and precision == "fp16":
                    shape = model_shape()
                    identity = EngineCacheMetadata(
                        onnx_sha256=digest,
                        tensorrt_version=str(import_module("tensorrt").__version__),
                        compute_capability=interop.compute_capability(),
                        precision=mode,
                        input_name=input_name,
                        shape_profile=ShapeProfile(shape, shape, shape),
                        engine_sha256=sha256_file(runner.engine_cache_path),
                    )
                    checks = {
                        "metadata_matches": report["engine"] == identity.as_dict()
                    }
                    if replay:
                        checks.update(
                            fp16_replay_checks(cold, report, cold_outputs, actual)
                        )
                    else:
                        cold = report
                        cold_outputs = actual
                    report["checks"] = checks
                    passed[label] = passed[label] and all(checks.values())
                report["passed"] = passed[label]
                path = evidence / f"operator-parity-{label}.json"
                with path.open("x", encoding="utf-8") as output_file:
                    json.dump(report, output_file, indent=2, allow_nan=False)
            finally:
                runner.close()
    finally:
        backend.close()
    assert (
        len(set(input_digests)) == 1
    ), "prepared input changed across precision profiles"
    required = {precision}
    if precision == "fp16":
        required.add("fp16-cached")
    if "fp32-no-tf32" in passed:
        required.update(("fp32", "fp32-no-tf32"))
    failures = sorted(label for label in required if not passed[label])
    assert not failures, f"operator parity failed for {failures}; see {evidence}"
