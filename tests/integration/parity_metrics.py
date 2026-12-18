"""Per-output diagnostics for the operator's physical parity run."""

from importlib import import_module
from types import ModuleType
from typing import Any

from imx_camera_toolkit.inference import TensorRTRunner


class ParityRunner(TensorRTRunner):
    """Inspect cold engine builds without changing normal inference metadata."""

    builder_flags: dict[str, bool | None]

    def _configure_tf32(self, trt: ModuleType, config: Any) -> None:
        """Read back math flags after applying the selected build policy."""
        super()._configure_tf32(trt, config)
        self.builder_flags = {}
        for name in ("FP16", "TF32", "INT8", "BF16"):
            flag = getattr(trt.BuilderFlag, name, None)
            self.builder_flags[name] = (
                bool(config.get_flag(flag)) if flag is not None else None
            )

    def bindings(self) -> list[dict[str, Any]]:
        """Describe resolved device strides in elements without exposing addresses."""
        assert self._context is not None and self._engine is not None
        return [
            {
                "name": name,
                "mode": "output" if name in self._output_names else "input",
                "shape": list(shape),
                "dtype": str(self._tensor_dtypes[name]),
                "strides_elements": list(self._context.get_tensor_strides(name)),
                "format": str(self._engine.get_tensor_format(name)),
            }
            for name, shape in self._tensor_shapes.items()
        ]


class NoTF32Runner(ParityRunner):
    """Force the diagnostic FP32 arm to build without TF32 permission."""

    _disable_tf32 = True


def compare_outputs(
    actual: dict[str, Any], expected: dict[str, Any], *, rtol: float, atol: float
) -> list[dict[str, Any]]:
    """Compare finite tensor elements against the ONNX Runtime reference."""
    np = import_module("numpy")

    rows = []
    for name in sorted(expected.keys() | actual.keys()):
        row: dict[str, Any] = {"name": name, "passed": False}
        rows.append(row)
        for label, tensors in (("tensorrt", actual), ("onnxruntime", expected)):
            if name in tensors:
                tensor = tensors[name]
                finite = tensor[np.isfinite(tensor)]
                row[label + "_shape"] = list(tensor.shape)
                row[label + "_dtype"] = str(tensor.dtype)
                row[label + "_strides_bytes"] = list(tensor.strides)
                row[label + "_owns_data"] = bool(tensor.flags.owndata)
                row[label + "_range"] = (
                    [float(finite.min()), float(finite.max())] if finite.size else None
                )
        if name not in actual or name not in expected:
            continue
        got, want = actual[name].astype(np.float64), expected[name].astype(np.float64)
        if got.shape != want.shape or not got.size:
            continue
        valid = np.isfinite(got) & np.isfinite(want)
        error = np.abs(got[valid] - want[valid])
        magnitude = np.abs(want[valid])
        nonzero = magnitude != 0
        row["elements"] = int(got.size)
        failed = np.array(~valid)
        failed[valid] = error > atol + rtol * magnitude
        row["failed_elements"] = int(np.count_nonzero(failed))
        if row["failed_elements"]:
            row["first_failed_index"] = [
                int(i) for i in np.unravel_index(failed.argmax(), failed.shape)
            ]
        row["nonfinite_pairs"] = int(got.size - error.size)
        row["max_abs_error"] = float(error.max()) if error.size else None
        row["max_relative_error_nonzero_reference"] = (
            float((error[nonzero] / magnitude[nonzero]).max())
            if nonzero.any()
            else None
        )
        row["passed"] = row["failed_elements"] == 0
    return rows
