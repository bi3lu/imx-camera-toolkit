"""Collect allowlisted remote MCP audit events and bounded local metrics."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from secrets import token_bytes
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from .contracts import MAX_SAFE_INTEGER
from .errors import ErrorCode, MCPError

if TYPE_CHECKING:
    from ..camera_control.models.camera import CameraControlUpdate
    from .remote_auth import RemotePrincipal

AuditOutcome = Literal[
    "completed", "denied", "invalid", "limited", "timed_out", "cancelled", "failed"
]
AuditStage = Literal["ingress", "http", "authorization", "subject", "dispatch", "sdk"]
Operation = Literal["http", "discovery", "mcp", "tools_list", "tool_call"]
_CONTROL_FIELDS = (
    "exposure_us",
    "gain",
    "awb_mode",
    "awb_locked",
    "denoise_mode",
    "denoise_strength",
    "sensor_mode",
    "hdr_enabled",
)
_INGRESS_LOGS_PER_SECOND = 128
_DURATION_BUCKETS_MS = (10, 50, 100, 250, 500, 1000, 2000, 4000)
_AUDIT_LOGGER = logging.getLogger("imx_camera_toolkit.mcp.audit")


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """One audit record containing only approved data."""

    request_id: str
    timestamp_unix_ns: int
    operation: Operation
    tool: str | None
    principal: str | None
    outcome: AuditOutcome
    duration_ms: float
    stage: AuditStage
    event: Literal["request", "control_intent", "control_result"] = "request"
    control_fields: tuple[str, ...] = ()
    control_revision: int | None = None


@dataclass(slots=True)
class RequestAudit:
    """Hold the redacted state shared by HTTP and SDK for one request."""

    request_id: str = field(default_factory=lambda: uuid4().hex)
    started_ns: int = field(default_factory=time.monotonic_ns)
    operation: Operation = "http"
    tool: str | None = None
    principal: str | None = None
    stage: AuditStage = "ingress"
    outcome: AuditOutcome | None = None

    def event(self, outcome: AuditOutcome) -> AuditEvent:
        """Create a timestamped record with elapsed monotonic time."""
        return AuditEvent(
            self.request_id,
            time.time_ns(),
            self.operation,
            self.tool,
            self.principal,
            outcome,
            (time.monotonic_ns() - self.started_ns) / 1_000_000,
            self.stage,
        )


current_audit: ContextVar[RequestAudit | None] = ContextVar(
    "mcp_request_audit", default=None
)


def observe_tool_error(code: ErrorCode) -> None:
    """Classify a domain error without copying its payload or cause."""
    audit = current_audit.get()
    if audit is not None:
        audit.outcome = _error_outcome(code)


def _error_outcome(code: ErrorCode) -> AuditOutcome:
    """Classify a sanitized tool failure for both audit records."""
    outcomes: dict[ErrorCode, AuditOutcome] = {
        "permission_denied": "denied",
        "rate_limited": "limited",
        "payload_too_large": "limited",
        "request_timeout": "timed_out",
        "invalid_argument": "invalid",
    }
    return outcomes.get(code, "failed")


class _RemoteLogFilter(logging.Filter):
    """Suppress unstructured dependency records within a remote request."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Allow unrelated requests and local stdio diagnostics through."""
        return current_audit.get() is None


@contextmanager
def redact_dependency_logs() -> Iterator[None]:
    """Filter loaded transport and toolkit loggers for the ASGI lifespan.

    Python logger filters apply at the point of emission. The remote deployment
    must also allowlist outputs at its server, proxy and collector boundaries.
    """
    guard = _RemoteLogFilter()
    namespaces = (
        "mcp",
        "httpx2",
        "httpcore2",
        "hpack",
        "h2",
        "uvicorn",
        "imx_camera_toolkit",
    )
    loggers = [
        logger
        for name, logger in logging.Logger.manager.loggerDict.copy().items()
        if isinstance(logger, logging.Logger)
        and logger is not _AUDIT_LOGGER
        and name.split(".", 1)[0] in namespaces
    ]
    for logger in loggers:
        logger.addFilter(guard)
    try:
        yield
    finally:
        for logger in loggers:
            logger.removeFilter(guard)


def _log(event: AuditEvent) -> None:
    """Send the allowlisted JSON record to the local logging configuration."""
    _AUDIT_LOGGER.info("%s", json.dumps(asdict(event), separators=(",", ":")))


@dataclass(frozen=True, slots=True)
class MetricSample:
    """Count and time requests for one fixed operation, tool and outcome."""

    operation: Operation
    tool: str | None
    outcome: AuditOutcome
    count: int
    duration_ms_sum: float
    duration_bucket_counts: tuple[int, ...]


@dataclass(slots=True)
class _Timing:
    """Accumulate elapsed time without retaining individual observations."""

    duration_ms_sum: float = 0.0
    buckets: list[int] = field(
        default_factory=lambda: [0] * (len(_DURATION_BUCKETS_MS) + 1)
    )


class RemoteTelemetry:
    """Collect event-loop request metrics and audit the single control worker."""

    duration_buckets_ms = _DURATION_BUCKETS_MS

    def __init__(
        self,
        tools: Collection[str],
        *,
        control_sink: Callable[[AuditEvent], None] | None = None,
    ) -> None:
        """Initialize an app-local pseudonym key and optional write audit sink.

        The control sink must acknowledge a durable local record by returning,
        or raise on failure. It must bound its own storage and blocking time.
        """
        self._tools = frozenset(tools)
        self._key = token_bytes(32)
        self._control_sink = control_sink
        self._writes_blocked = False
        self._timings: dict[tuple[Operation, str | None, AuditOutcome], _Timing] = {}
        self._log_second = -1
        self._logged = 0
        self.dropped_events = 0
        self.sink_failures = 0

    def identify(self, audit: RequestAudit, principal: RemotePrincipal) -> None:
        """Derive a stable per-app pseudonym from a verified issuer and subject."""
        identity = json.dumps([principal.issuer, principal.subject]).encode("ascii")
        audit.principal = hmac.new(self._key, identity, hashlib.sha256).hexdigest()[:32]

    def finish(self, audit: RequestAudit, outcome: AuditOutcome) -> None:
        """Count all requests and cap logs for attempts rejected at ingress."""
        event = audit.event(outcome)
        tool = event.tool if event.tool in self._tools else None
        key = (event.operation, tool, event.outcome)
        if key not in self._timings:
            self._timings[key] = _Timing()
        timing = self._timings[key]
        timing.duration_ms_sum += event.duration_ms
        index = sum(event.duration_ms > bound for bound in self.duration_buckets_ms)
        timing.buckets[index] += 1

        if event.stage == "ingress" and event.outcome == "limited":
            second = time.monotonic_ns() // 1_000_000_000
            if second != self._log_second:
                self._log_second = second
                self._logged = 0
            if self._logged >= _INGRESS_LOGS_PER_SECOND:
                self.dropped_events += 1
                return
            self._logged += 1
        try:
            _log(replace(event, tool=tool))
        except Exception:
            self.sink_failures += 1

    def snapshot(self) -> tuple[MetricSample, ...]:
        """Return local series with disjoint buckets and a final overflow bucket."""
        return tuple(
            MetricSample(
                *key, sum(timing.buckets), timing.duration_ms_sum, tuple(timing.buckets)
            )
            for key, timing in self._timings.items()
        )

    def apply_control(
        self,
        apply: Callable[[], CameraControlUpdate],
        *,
        requested_fields: Collection[str] = (),
    ) -> CameraControlUpdate:
        """Audit an already authorized control transition before allowing mutation.

        The controller callback validates and commits atomically. An unavailable
        sink rejects the write before the callback. A result sink failure after
        the callback blocks further writes for this app instance.

        Raises:
            MCPError: If the request has no verified identity or audit is unavailable.
        """
        audit = current_audit.get()
        sink = self._control_sink
        if (
            audit is None
            or audit.principal is None
            or audit.stage != "sdk"
            or audit.tool != "camera_set_controls"
            or audit.tool not in self._tools
            or sink is None
            or self._writes_blocked
        ):
            raise MCPError("internal_error")

        intent = replace(
            audit.event("completed"),
            event="control_intent",
            control_fields=tuple(
                name for name in _CONTROL_FIELDS if name in requested_fields
            ),
        )
        try:
            sink(intent)
        except Exception:
            self.sink_failures += 1
            raise MCPError("internal_error") from None

        try:
            update = apply()
        except MCPError as error:
            outcome = _error_outcome(error.code)
            self._control_result(
                sink, replace(audit.event(outcome), event="control_result")
            )
            raise
        except BaseException:
            self._control_result(
                sink, replace(audit.event("failed"), event="control_result")
            )
            raise

        fields = tuple(
            name for name in _CONTROL_FIELDS if name in update.changed_fields
        )
        revision = update.revision if 0 <= update.revision <= MAX_SAFE_INTEGER else None
        self._control_result(
            sink,
            replace(
                audit.event("completed"),
                event="control_result",
                control_fields=fields,
                control_revision=revision,
            ),
        )
        return update

    def _control_result(
        self, sink: Callable[[AuditEvent], None], event: AuditEvent
    ) -> None:
        """Preserve a committed outcome if final audit recording fails."""
        try:
            sink(event)
        except Exception:
            self.sink_failures += 1
            self._writes_blocked = True
