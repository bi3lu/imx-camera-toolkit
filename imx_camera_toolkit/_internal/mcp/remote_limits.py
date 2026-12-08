"""Bound admission to the remote MCP app on its asyncio event loop."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .contracts import HARD_SNAPSHOT_LIMITS

if TYPE_CHECKING:
    from .remote_auth import RemotePrincipal

MAX_BODY_BYTES = 64 * 1024
MAX_RESPONSE_BYTES = HARD_SNAPSHOT_LIMITS.max_response_bytes
UPLOAD_SECONDS = 1.0
REQUEST_SECONDS = 4.0
_NS_PER_SECOND = 1_000_000_000
_INGRESS_ACTIVE = 16
_INGRESS_RATE = 60
_INGRESS_BURST = 32
_WORK_ACTIVE = 8
_PRINCIPAL_ACTIVE = 2
_PRINCIPAL_RATE = 15
_PRINCIPAL_BURST = 16
_PRINCIPAL_CAPACITY = 256
_PRINCIPAL_IDLE_NS = 60 * _NS_PER_SECOND
_PRINCIPAL_SWEEP_SECONDS = 5
_TOOL_CAPACITY = {"camera_set_controls": 1, "camera_snapshot": 2, "inference_latest": 1}
_OTHER_TOOL_CAPACITY = 4


class AdmissionDenied(Exception):
    """Reject remote work before queueing it."""

    def __init__(self, status: int) -> None:
        """Carry a transport status without any principal information."""
        super().__init__(status)
        self.status = status


@dataclass(slots=True)
class _Bucket:
    """Refill credits on demand using a monotonic clock."""

    credit: float
    updated_ns: int

    def take(self, now: int, rate: int, burst: int) -> bool:
        """Charge one attempt if enough credit has accrued."""
        self.credit = min(
            burst, self.credit + (now - self.updated_ns) * rate / _NS_PER_SECOND
        )
        self.updated_ns = now

        if self.credit < 1:
            return False

        self.credit -= 1
        return True


@dataclass(slots=True)
class _PrincipalBudget:
    """Account for a subject across its credentials and active requests."""

    bucket: _Bucket
    active: int = 0
    tools: set[str] = field(default_factory=set)


@dataclass(slots=True)
class RemoteRequest:
    """Keep remote capacity through response delivery and background work."""

    principal: RemotePrincipal
    tool: str | None
    deadline_ns: int
    _release: Callable[[], None]
    closed: bool = field(default=False, init=False)
    _pending: int = field(default=0, init=False)

    def track(self, future: asyncio.Future[Any]) -> None:
        """Track a host task or executor future until it actually finishes."""
        self._pending += 1
        future.add_done_callback(self._completed)

    def _completed(self, _: asyncio.Future[Any]) -> None:
        """Return admission once the last detached operation has finished."""
        self._pending -= 1

        if self.closed and not self._pending:
            self._release()

    def close(self) -> None:
        """End HTTP admission and release capacity when no work remains."""
        if self.closed:
            return

        self.closed = True

        if not self._pending:
            self._release()


class RemoteAdmission:
    """Apply fixed process, subject and tool budgets without a waiting queue."""

    def __init__(self, clock: Callable[[], int] = time.monotonic_ns) -> None:
        """Initialize admission before opening the remote listener."""
        self._clock = clock
        self._ingress = _Bucket(_INGRESS_BURST, clock())
        self._incoming = 0
        self._active = 0
        self._principals: dict[tuple[str, str], _PrincipalBudget] = {}
        self._tools: dict[str, int] = {}

    def enter_ingress(self) -> None:
        """Reserve an HTTP slot before reading or introspecting a request."""
        if self._incoming >= _INGRESS_ACTIVE:
            raise AdmissionDenied(503)

        if not self._ingress.take(self._clock(), _INGRESS_RATE, _INGRESS_BURST):
            raise AdmissionDenied(429)

        self._incoming += 1

    def leave_ingress(self) -> None:
        """Return an HTTP slot when the request handler exits."""
        self._incoming -= 1

    def charge(self, principal: RemotePrincipal) -> None:
        """Charge a verified subject before decoding JSON, expiring idle entries."""
        now = self._clock()
        key = (principal.issuer, principal.subject)
        budget = self._principals.get(key)

        if budget is None:
            if len(self._principals) >= _PRINCIPAL_CAPACITY:
                self._expire_idle(now)

            if len(self._principals) >= _PRINCIPAL_CAPACITY:
                raise AdmissionDenied(503)

            budget = _PrincipalBudget(_Bucket(_PRINCIPAL_BURST, now))
            self._principals[key] = budget

        if not budget.bucket.take(now, _PRINCIPAL_RATE, _PRINCIPAL_BURST):
            raise AdmissionDenied(429)

    async def sweep_idle(self) -> None:
        """Remove expired entries even when no more requests arrive."""
        while True:
            await asyncio.sleep(_PRINCIPAL_SWEEP_SECONDS)
            self._expire_idle(self._clock())

    def _expire_idle(self, now: int) -> None:
        """Expire the rate state of inactive subjects idle for a full interval."""
        for key, entry in tuple(self._principals.items()):
            if not entry.active and now - entry.bucket.updated_ns >= _PRINCIPAL_IDLE_NS:
                del self._principals[key]

    def reserve(
        self, principal: RemotePrincipal, tool: str | None, deadline_ns: int
    ) -> RemoteRequest:
        """Reserve previously charged work for a validated, enabled tool or RPC."""
        budget = self._principals[(principal.issuer, principal.subject)]

        if budget.active >= _PRINCIPAL_ACTIVE or (
            tool is not None and tool in budget.tools
        ):
            raise AdmissionDenied(429)

        if self._active >= _WORK_ACTIVE or (
            tool is not None
            and self._tools.get(tool, 0)
            >= _TOOL_CAPACITY.get(tool, _OTHER_TOOL_CAPACITY)
        ):
            raise AdmissionDenied(503)

        self._active += 1
        budget.active += 1

        if tool is not None:
            budget.tools.add(tool)
            self._tools[tool] = self._tools.get(tool, 0) + 1

        def release() -> None:
            """Return the same request slots after all work settles."""
            self._active -= 1
            budget.active -= 1

            if tool is not None:
                budget.tools.remove(tool)
                self._tools[tool] -= 1

        return RemoteRequest(principal, tool, deadline_ns, release)
