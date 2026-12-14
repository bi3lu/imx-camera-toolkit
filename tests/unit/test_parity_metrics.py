"""Regression cases for operator-model parity evidence."""

import json

import pytest

from tests.integration.parity_metrics import compare_outputs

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
