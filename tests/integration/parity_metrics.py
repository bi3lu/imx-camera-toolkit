"""Per-output diagnostics for the operator's physical parity run."""

from importlib import import_module
from typing import Any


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
        row["failed_elements"] = int(
            got.size - np.count_nonzero(error <= atol + rtol * magnitude)
        )
        row["nonfinite_pairs"] = int(got.size - error.size)
        row["max_abs_error"] = float(error.max()) if error.size else None
        row["max_relative_error_nonzero_reference"] = (
            float((error[nonzero] / magnitude[nonzero]).max())
            if nonzero.any()
            else None
        )
        row["passed"] = row["failed_elements"] == 0
    return rows
