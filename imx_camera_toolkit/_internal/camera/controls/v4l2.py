"""V4L2 runtime controls for Jetson CSI sensors."""

from __future__ import annotations

import math
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path

from ..errors import CameraReadError
from .argus import parse_argus_property

_SYS = Path("/sys")


def _fixed_value(value: str) -> str:
    """Reject variable ranges before issuing a single sensor control."""
    endpoints = value.split()
    if len(endpoints) != 2 or endpoints[0] != endpoints[1]:
        raise CameraReadError("Live sensor controls require equal endpoints")
    return endpoints[0]


def _gain_code(device: str, gain: float) -> int:
    """Encode IMX219 linear gain using the bound sensor's device tree.

    The live handler has no Argus mode index. Require the same encoding and
    a valid request across all declared modes before writing either control.
    """
    if not math.isfinite(gain) or gain <= 0:
        raise CameraReadError("Invalid live sensor gain")
    try:
        name = (
            (_SYS / "class/video4linux" / Path(device).name / "name")
            .read_text()
            .strip()
        )
        if "imx219" not in name.lower():
            # Preserve the existing tenths-of-a-decibel path for other sensors.
            return round(200 * math.log10(gain))
        match = re.fullmatch(r"vi-output, imx219 ([0-9]+-[0-9a-f]{4})", name, re.I)
        if not match:
            raise ValueError("Unknown IMX219 binding")
        node = _SYS / "bus/i2c/devices" / match[1] / "of_node"
        decibel = node / "use_decibel_gain"
        if decibel.exists() and decibel.read_bytes().rstrip(b"\0") != b"false":
            raise ValueError("Expected linear IMX219 gain")
        codes: set[int] = set()
        for mode in node.iterdir():
            if not re.fullmatch(r"mode[0-9]+", mode.name):
                continue
            factor, low, high, step = (
                int((mode / field).read_bytes().rstrip(b"\0"))
                for field in (
                    "gain_factor",
                    "min_gain_val",
                    "max_gain_val",
                    "step_gain_val",
                )
            )
            scaled = gain * factor
            if factor <= 0 or step <= 0 or not 0 < low <= scaled <= high:
                raise ValueError("Unsupported IMX219 gain")
            code = low + round((scaled - low) / step) * step
            if code > high:
                raise ValueError("Gain rounds outside sensor range")
            codes.add(code)
        if len(codes) != 1:
            raise ValueError("Missing or inconsistent gain codes")
        return codes.pop()
    except (OSError, ValueError, OverflowError) as error:
        raise CameraReadError("Cannot establish a supported V4L2 gain code") from error


class V4L2Controls:
    """Apply exposure and gain updates through one V4L2 video device."""

    def __init__(self, sensor_id: int) -> None:
        """Associate controls with the video device for one Argus sensor."""
        self._device = f"/dev/video{sensor_id}"

    def apply_manual_controls(
        self,
        current: Sequence[str],
        requested: Sequence[str],
    ) -> None:
        """Apply changed exposure and gain ranges without restarting capture.

        JetPack 6 can pass an invalid maximum range through dynamic
        ``nvarguscamerasrc`` updates. V4L2 bypasses that path while retaining
        the active preview.
        """
        current_values = dict(parse_argus_property(value) for value in current)
        requested_values = dict(parse_argus_property(value) for value in requested)
        controls: list[str] = []

        exposure_range = requested_values.get("exposuretimerange")

        if (
            exposure_range != current_values.get("exposuretimerange")
            and exposure_range is not None
        ):
            exposure_ns = int(_fixed_value(exposure_range))
            if exposure_ns <= 0 or exposure_ns % 1_000:
                raise CameraReadError("Expected whole positive exposure microseconds")
            controls.append(f"exposure={exposure_ns // 1_000}")

        gain_range = requested_values.get("gainrange")

        if gain_range != current_values.get("gainrange") and gain_range is not None:
            gain = float(_fixed_value(gain_range))
            controls.append(f"gain={_gain_code(self._device, gain)}")

        self.set_controls(controls)

    def set_exposure(self, exposure_us: int) -> None:
        """Set one fixed exposure duration in microseconds."""
        self.set_controls([f"exposure={exposure_us}"])

    def set_controls(self, controls: Sequence[str]) -> None:
        """Apply one atomic list of V4L2 control assignments.

        Args:
            controls: ``v4l2-ctl`` assignments without the ``--set-ctrl``
                prefix.

        Raises:
            CameraReadError: If the V4L2 control device cannot apply a setting.
        """
        if not controls:
            return

        command = ["v4l2-ctl", "-d", self._device, f"--set-ctrl={','.join(controls)}"]

        try:
            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=2.0,
            )

        except (OSError, subprocess.TimeoutExpired) as error:
            raise CameraReadError(
                f"Could not apply V4L2 camera controls: {error}"
            ) from error

        if result.returncode != 0:
            message = result.stderr.strip() or result.stdout.strip()
            raise CameraReadError(f"Could not apply V4L2 camera controls: {message}")
