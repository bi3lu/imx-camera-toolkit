"""Bind remote live writes to the application's primary camera controller."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection
from dataclasses import dataclass

from ..camera_control.models import CameraControlUpdate
from ..camera_control.runtime.controller import CameraController
from .contracts import MAX_SAFE_INTEGER
from .errors import MCPError
from .validation import _camera_arguments

CONTROL_TOOL = "camera_set_controls"
_PROPERTY = {"gain": "gainrange", "exposure_us": "exposuretimerange"}


@dataclass(frozen=True)
class ControlPolicy:
    """Declare permitted primary-camera fields and a positive write interval."""

    controller: CameraController
    cooldown_ms: int
    exposure_us: tuple[int, int] | None = None
    gain: tuple[float, float] | None = None

    @property
    def fields(self) -> frozenset[str]:
        """Return the fields with explicit application-supplied bounds."""
        return frozenset(key for key in _PROPERTY if getattr(self, key) is not None)

    def accepts(self, field: str, value: object) -> bool:
        """Check the wire type and the application's inclusive sensor range."""
        bounds = self.exposure_us if field == "exposure_us" else self.gain
        return (
            bounds is not None
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and (field != "exposure_us" or type(value) is int)
            and bounds[0] <= value <= bounds[1]
        )

    def __post_init__(self) -> None:
        """Reject ambiguous policy before capture starts."""
        if not self.fields:
            raise ValueError("configure at least one live control range")
        for field in self.fields:
            bounds = getattr(self, field)
            maximum = 10_000_000 if field == "exposure_us" else 1024
            if (
                not isinstance(bounds, tuple)
                or len(bounds) != 2
                or not all(type(v) in (float, int) for v in bounds)
                or not 0 < bounds[0] <= bounds[1] <= maximum
                or (field == "exposure_us" and not all(type(v) is int for v in bounds))
            ):
                raise ValueError("invalid live control range")

        if (
            type(self.cooldown_ms) is not int
            or not 1 <= self.cooldown_ms <= MAX_SAFE_INTEGER
        ):
            raise ValueError("cooldown_ms must be a positive safe integer")

        if any(
            not self.controller.capabilities.supports(prop)
            for prop in {
                "aelock",
                "ispdigitalgainrange",
                *(_PROPERTY[k] for k in self.fields),
            }
        ):
            raise ValueError("controller does not support the configured live controls")


class LiveControls:
    """Share one camera cooldown across all remote operator identities."""

    def __init__(self, policy: ControlPolicy) -> None:
        """Bind validated policy to one resource server."""
        self.policy = policy
        self._next_ns = 0

    def requested_fields(self, arguments: object) -> tuple[str, ...]:
        """Select known field names for audit even when a value is invalid."""
        patch = arguments.get("controls") if isinstance(arguments, dict) else None
        if not isinstance(patch, dict):
            return ()
        return tuple(sorted(self.policy.fields.intersection(patch)))

    def apply(
        self, arguments: object, authorized: Callable[[], bool]
    ) -> CameraControlUpdate:
        """Validate the entire request and admit one live transition atomically."""
        args = _camera_arguments(arguments, frozenset({"camera_id", "controls"}))
        controls = args.get("controls")

        if (
            not isinstance(controls, dict)
            or not controls
            or not controls.keys() <= self.policy.fields
        ):
            raise MCPError("invalid_argument")

        for field, value in controls.items():
            if value is not None and not self.policy.accepts(field, value):
                raise MCPError("invalid_argument")

        def admit(update: CameraControlUpdate) -> None:
            """Recheck identity lifetime, restart policy and camera-wide cooldown."""
            if not authorized() or update.restart_required:
                raise MCPError("permission_denied")

            if update.changed_fields:
                now = time.monotonic_ns()

                if now < self._next_ns:
                    raise MCPError(
                        "rate_limited",
                        retry_after_ms=(self._next_ns - now + 999_999) // 1_000_000,
                    )

                self._next_ns = now + self.policy.cooldown_ms * 1_000_000

        return self.policy.controller.update_live_exposure(
            **controls, before_apply=admit
        )


def control_result(
    update: CameraControlUpdate, fields: Collection[str]
) -> dict[str, object]:
    """Project the committed revision and only settings exposed by policy."""
    return {
        "schema_version": 1,
        "camera_id": "primary",
        "settings": {key: getattr(update.settings, key) for key in sorted(fields)},
        "outcome": "applied" if update.changed_fields else "unchanged",
        "revision": update.revision,
        "restart_required": update.restart_required,
    }
