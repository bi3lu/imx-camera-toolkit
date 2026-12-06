"""Verify local telemetry bounds and the fail-closed control audit contract."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from imx_camera_toolkit._internal.camera_control.models.camera import (
    CameraControlUpdate,
    CameraSettings,
)
from imx_camera_toolkit._internal.mcp import telemetry
from imx_camera_toolkit._internal.mcp.errors import MCPError
from imx_camera_toolkit._internal.mcp.telemetry import (
    AuditEvent,
    RemoteTelemetry,
    RequestAudit,
    current_audit,
)


def test_telemetry_bounds_logging_without_losing_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain counts after the log budget is spent, with fixed tool labels."""
    emitted: list[AuditEvent] = []
    now = 0
    monkeypatch.setattr(telemetry, "_INGRESS_LOGS_PER_SECOND", 1)
    monkeypatch.setattr(telemetry, "_log", emitted.append)
    monkeypatch.setattr(
        telemetry, "time", SimpleNamespace(monotonic_ns=lambda: now, time_ns=lambda: 1)
    )
    tracker = RemoteTelemetry({"camera_status"})
    for index in range(10):
        tracker.finish(RequestAudit(started_ns=0, tool=f"private-{index}"), "limited")
    tracker.finish(
        RequestAudit(started_ns=0, operation="mcp", stage="sdk"), "completed"
    )
    now = 1_000_000_000
    tracker.finish(RequestAudit(started_ns=0, tool="unconfigured"), "limited")

    assert tracker.dropped_events == 9
    assert len(emitted) == 3
    assert all(event.tool is None for event in emitted)
    sample, completed = tracker.snapshot()
    assert completed.outcome == "completed" and completed.count == 1
    assert sample.tool is None
    assert sample.count == 11
    assert sample.duration_ms_sum == 1000
    assert sample.duration_bucket_counts[0] == 10
    assert sample.duration_bucket_counts[tracker.duration_buckets_ms.index(1000)] == 1


def test_control_audit_records_only_committed_fields_and_revision() -> None:
    """Require the intent before mutation and correlate successful or failed writes."""
    events: list[AuditEvent] = []
    tracker = RemoteTelemetry({"camera_set_controls"}, control_sink=events.append)
    audit = RequestAudit(
        operation="tool_call",
        tool="camera_set_controls",
        principal="pseudonym",
        stage="sdk",
    )
    settings = CameraSettings()
    update = CameraControlUpdate(
        7,
        settings,
        replace(settings, exposure_us=12345),
        ("exposure_us", "private-field"),
        ("private-property",),
    )

    def apply() -> CameraControlUpdate:
        """Verify intent precedes committing and return applied settings."""
        assert len(events) == 1
        assert events[0].event == "control_intent"
        return update

    def fail() -> CameraControlUpdate:
        """Simulate a controller that raises without committing."""
        raise ValueError("private-control-value")

    context = current_audit.set(audit)
    try:
        assert tracker.apply_control(apply) is update
        with pytest.raises(ValueError, match="private-control-value"):
            tracker.apply_control(fail)
    finally:
        current_audit.reset(context)

    assert [event.event for event in events] == [
        "control_intent",
        "control_result",
        "control_intent",
        "control_result",
    ]
    assert all(event.request_id == audit.request_id for event in events)
    assert events[1].control_revision == 7
    assert events[1].control_fields == ("exposure_us",)
    assert events[1].outcome == "completed"
    assert events[3].outcome == "failed"
    assert events[3].control_revision is None
    assert events[3].control_fields == ()
    assert "private-" not in repr(events)


@pytest.mark.parametrize("phase", ["missing", "intent", "result"])
def test_control_audit_failure_blocks_mutation(
    phase: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Fail closed before writes and preserve committed transitions on sink failure."""
    audit = RequestAudit(
        operation="tool_call",
        tool="camera_set_controls",
        principal="pseudonym",
        stage="sdk",
    )
    calls = 0
    settings = CameraSettings()
    update = CameraControlUpdate(1, settings, settings, (), ())

    def apply() -> CameraControlUpdate:
        """Count committed transitions."""
        nonlocal calls
        calls += 1
        return update

    def sink(event: AuditEvent) -> None:
        """Report an unavailable sink at the chosen stage."""
        if event.event == f"control_{phase}":
            raise OSError("/private/audit-path")

    tracker = RemoteTelemetry(
        {"camera_set_controls"}, control_sink=None if phase == "missing" else sink
    )
    context = current_audit.set(audit)
    try:
        if phase == "result":
            assert tracker.apply_control(apply) is update
        with pytest.raises(MCPError, match="The tool could not complete the request"):
            tracker.apply_control(apply)
    finally:
        current_audit.reset(context)

    assert calls == int(phase == "result")
    assert tracker.sink_failures == int(phase != "missing")
    assert "/private/audit-path" not in caplog.text
