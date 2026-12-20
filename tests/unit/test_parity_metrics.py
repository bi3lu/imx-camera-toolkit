"""Regression cases for operator-model parity evidence."""

import json
from typing import Any

import pytest

from tests.integration.parity_metrics import compare_outputs, fp16_replay_checks

np = pytest.importorskip("numpy")


def test_parity_counts_failures_and_preserves_structural_mismatches() -> None:
    """Count finite and nonfinite failures without broadcasting missing outputs."""
    got = {
        "scores": np.array([0.0, 0.125, 10.5, np.inf]),
        "extra": np.zeros(2),
        "shape": np.ones((1, 2)),
    }
    want = {
        "scores": np.array([0.0, 0.0, 10.0, np.inf]),
        "missing": np.zeros(1),
        "shape": np.ones(2),
    }
    rows = {row["name"]: row for row in compare_outputs(got, want, rtol=0.05, atol=0)}
    json.dumps(rows, allow_nan=False)
    assert all(not row["passed"] for row in rows.values())
    assert set(rows) == {"scores", "extra", "missing", "shape"}
    scores = rows["scores"]
    assert scores["failed_elements"] == 2 and scores["nonfinite_pairs"] == 1
    assert scores["max_abs_error"] == 0.5
    assert scores["max_relative_error_nonzero_reference"] == 0.05
    assert scores["tensorrt_range"] == [0, 10.5]


def test_zero_reference_uses_absolute_tolerance() -> None:
    """Accept an inclusive absolute tolerance for an all-zero reference."""
    (row,) = compare_outputs(
        {"out": np.array([0.125])}, {"out": np.zeros(1)}, rtol=0, atol=0.125
    )
    assert row["passed"] and row["failed_elements"] == 0
    assert row["max_relative_error_nonzero_reference"] is None


def test_first_divergence_and_output_ownership() -> None:
    """Locate a mismatch in a strided view without exporting raw values."""
    values = np.zeros((2, 4), dtype=np.float32)
    values[1, 2] = 0.01
    (row,) = compare_outputs(
        {"out": values[:, ::2]}, {"out": np.zeros((2, 2))}, rtol=0.001, atol=0.001
    )
    assert row["first_failed_index"] == [1, 1]
    assert row["tensorrt_strides_bytes"] == [16, 8]
    assert not row["tensorrt_owns_data"]
    assert row["onnxruntime_owns_data"]


def test_channel_errors_locate_worst_failure_without_exporting_values() -> None:
    """Distinguish a large passing error from the worst failing channel entry."""
    want = np.array([[[100.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    got = np.array([[[101.0, np.inf, 0.0], [0.125, 0.0, 0.0], [0.25, 0.0, 0.0]]])
    (row,) = compare_outputs({"out": got}, {"out": want}, rtol=0.02, atol=0.02)
    assert row["failed_elements"] == 3
    assert row["channel_axis"] == 2
    assert row["failed_channels"] == [
        {
            "channel": 0,
            "failed_elements": 2,
            "nonfinite_pairs": 0,
            "representative_index": [0, 2, 0],
            "max_failed_abs_error": 0.25,
        },
        {
            "channel": 1,
            "failed_elements": 1,
            "nonfinite_pairs": 1,
            "representative_index": [0, 0, 1],
            "max_failed_abs_error": None,
        },
    ]
    json.dumps(row, allow_nan=False)


def test_fp16_replay_rejects_rebuilds_and_identity_drift() -> None:
    """Reject changed cache, binding or input evidence even for close outputs."""
    cold: dict[str, Any] = {
        "engine_cache_hit": False,
        "builder_flags": {"FP16": True},
        "engine": {"engine_sha256": "a" * 64},
        "bindings": [{"name": "out"}],
        "input_sha256": "b" * 64,
        "preprocessing": {"layout": "NCHW"},
    }
    hit = dict(cold, engine_cache_hit=True, builder_flags=None)
    outputs = {"out": np.ones((1, 2))}
    assert all(fp16_replay_checks(cold, hit, outputs, outputs).values())
    for key in cold:
        changed = dict(hit)
        changed[key] = (
            cold[key] if key in {"engine_cache_hit", "builder_flags"} else None
        )
        assert not all(fp16_replay_checks(cold, changed, outputs, outputs).values())
    disabled = dict(cold, builder_flags={"FP16": False})
    assert not fp16_replay_checks(disabled, hit, outputs, outputs)["cold_fp16_build"]
    drift = {"out": outputs["out"] + 0.001}
    assert not fp16_replay_checks(cold, hit, outputs, drift)["same_outputs"]
