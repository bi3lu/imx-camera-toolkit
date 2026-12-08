"""Register camera tools on the optional MCP SDK 2.3 server."""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Callable, Collection
from copy import deepcopy
from dataclasses import asdict, dataclass
from importlib.resources import files
from math import ceil
from typing import TYPE_CHECKING, Any

from mcp import MCPError as ProtocolError
from mcp.server import ServerRequestContext
from mcp.server.context import CallNext, HandlerResult
from mcp.server.lowlevel import Server
from mcp_types import (
    INVALID_PARAMS,
    CallToolRequestParams,
    CallToolResult,
    ContentBlock,
    ImageContent,
    JSONRPCResponse,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
)
from pydantic import ValidationError

from imx_camera_toolkit import __version__

from .control_adapter import CONTROL_TOOL, LiveControls, control_result
from .errors import MCPError, map_tool_errors
from .host import MCPHost
from .telemetry import RemoteTelemetry, current_audit, observe_tool_error
from .validation import (
    EMPTY_ARGUMENTS,
    parse_inference_latest_input,
    parse_snapshot_input,
    validate_camera_input,
    validate_inference_status_input,
)

if TYPE_CHECKING:
    from .remote_limits import RemoteRequest

OBSERVER_SCOPE = "mcp:camera:status"
SNAPSHOT_SCOPE = "mcp:snapshot:read"
SNAPSHOT_TOOL = "camera_snapshot"
INFERENCE_SCOPE = "mcp:inference:read"
INFERENCE_STATUS_TOOL = "inference_status"
INFERENCE_LATEST_TOOL = "inference_latest"
_REQUEST_TIMEOUT_NS = 1_000_000_000
_CALLS_PER_SECOND = 30
_CALL_BURST = 8
_NS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class _ToolSpec:
    """Bind advertised contract metadata to its required grant."""

    scope: str
    description: str
    input: str
    output: str
    dependencies: tuple[str, ...] = ()


CONTROL_SCOPE = "mcp:camera:control"

_TOOLS = {
    CONTROL_TOOL: _ToolSpec(
        CONTROL_SCOPE,
        "Apply allowlisted live camera controls.",
        "LiveControlInput",
        "LiveControlResult",
    ),
    "camera_status": _ToolSpec(
        OBSERVER_SCOPE,
        "Read the primary camera state and capture diagnostics.",
        "CameraInput",
        "CameraStatus",
    ),
    "camera_capabilities": _ToolSpec(
        OBSERVER_SCOPE,
        "Read cached sensor, capture, control, and JPEG capabilities.",
        "CameraInput",
        "CameraCapabilities",
        (
            "SensorMode",
            "ControlCapabilities",
            "ExposureBounds",
            "GainBounds",
            "SnapshotCapabilities",
        ),
    ),
    SNAPSHOT_TOOL: _ToolSpec(
        SNAPSHOT_SCOPE,
        "Return one fresh JPEG from the primary camera's existing preview source.",
        "SnapshotInput",
        "SnapshotMetadata",
    ),
    INFERENCE_STATUS_TOOL: _ToolSpec(
        INFERENCE_SCOPE,
        "Read cached status for the application's existing inference worker.",
        "InferenceStatusInput",
        "InferenceStatus",
        ("InferenceFrameCount", "InferenceDuration"),
    ),
    INFERENCE_LATEST_TOOL: _ToolSpec(
        INFERENCE_SCOPE,
        "Return a fresh cached inference result mapped by the application.",
        "InferenceLatestInput",
        "InferenceLatest",
        (
            "InferencePayload",
            "InferenceIdentifier",
            "InferencePayloadObject",
            "InferencePayloadValue",
        ),
    ),
}

DEFAULT_TOOLS = frozenset({"camera_status", "camera_capabilities"})


def tool_scopes(enabled_tools: Collection[str]) -> dict[str, str]:
    """Return the required grant for each enabled tool."""
    enabled = frozenset(enabled_tools)
    if not enabled <= _TOOLS.keys():
        raise ValueError("unknown configured MCP tool")
    return {name: spec.scope for name, spec in _TOOLS.items() if name in enabled}


def _tool(name: str, spec: _ToolSpec, schemas: dict[str, Any]) -> Tool:
    """Publish standalone schemas for offline client validation."""
    output = deepcopy(schemas[spec.output])
    if spec.dependencies:
        output["$defs"] = {key: deepcopy(schemas[key]) for key in spec.dependencies}
    return Tool(
        name=name,
        description=spec.description,
        input_schema=deepcopy(schemas[spec.input]),
        output_schema=output,
    )


def _tool_error(error: MCPError) -> CallToolResult:
    """Return only the contract's approved public error fields."""
    observe_tool_error(error.code)
    return CallToolResult(
        is_error=True,
        content=[TextContent(type="text", text=json.dumps(error.to_payload()))],
    )


def create_camera_server(
    host: MCPHost,
    *,
    enabled_tools: Collection[str] = DEFAULT_TOOLS,
    grants: Collection[str] = frozenset({OBSERVER_SCOPE}),
    controls: LiveControls | None = None,
    telemetry: RemoteTelemetry | None = None,
    remote_request: (
        Callable[[ServerRequestContext[Any]], RemoteRequest | None] | None
    ) = None,
) -> Server[Any]:
    """Create an SDK server with fixed launch grants or per-request grants.

    Construct the server before opening capture, then run it over the selected
    transport inside the entered host's lifespan. Dispatch uses one asyncio
    event loop. The server does not enter or close the host.

    Raises:
        ValueError: If the configured tool set contains an unknown tool name.
    """
    required_scopes = tool_scopes(enabled_tools)
    if CONTROL_TOOL in required_scopes and (
        remote_request is None or controls is None or telemetry is None
    ):
        raise ValueError("live control requires authenticated remote policy and audit")
    scopes = frozenset(grants)
    schemas = json.loads(
        files(__package__)
        .joinpath("tool-contracts.schema.json")
        .read_text(encoding="utf-8")
    )["$defs"]
    if controls is not None:
        for obj in (
            schemas["LiveControlInput"]["properties"]["controls"],
            schemas["LiveControlResult"]["properties"]["settings"],
        ):
            obj["properties"] = {
                key: obj["properties"][key] for key in sorted(controls.policy.fields)
            }
        inputs = schemas["LiveControlInput"]["properties"]["controls"]["properties"]
        for field in controls.policy.fields:
            low, high = getattr(controls.policy, field)
            inputs[field].update(minimum=low, maximum=high)
        schemas["LiveControlResult"]["properties"]["settings"]["required"] = sorted(
            controls.policy.fields
        )
    tools = {name: _tool(name, _TOOLS[name], schemas) for name in required_scopes}
    limits = host.snapshot_limits
    credit = float(_CALL_BURST)
    last_admission_ns = time.monotonic_ns()

    def remote_grants(request: RemoteRequest | None) -> frozenset[str]:
        """Use verified grants only while the HTTP request remains admitted."""
        if (
            request is None
            or request.closed
            or time.monotonic_ns() >= request.deadline_ns
            or time.time() >= request.principal.expires_at
        ):
            return frozenset()
        return request.principal.scopes

    async def list_tools(
        context: ServerRequestContext[Any], params: PaginatedRequestParams | None
    ) -> ListToolsResult:
        """Expose only the enabled tools allowed for this request."""
        if params is not None and params.cursor is not None:
            raise ProtocolError(INVALID_PARAMS, "Invalid cursor")

        allowed = (
            scopes if remote_request is None else remote_grants(remote_request(context))
        )
        return ListToolsResult(
            tools=[
                tool for name, tool in tools.items() if required_scopes[name] in allowed
            ]
        )

    async def call_tool(
        context: ServerRequestContext[Any], params: CallToolRequestParams
    ) -> CallToolResult:
        """Authorize and validate before consuming adapter capacity."""
        nonlocal credit, last_admission_ns
        name = params.name

        if name not in required_scopes:
            raise ProtocolError(INVALID_PARAMS, "Unknown tool")

        arguments = (
            params.arguments
            if "arguments" in params.model_fields_set
            else EMPTY_ARGUMENTS
        )

        try:
            with map_tool_errors():
                request = None if remote_request is None else remote_request(context)

                if remote_request is None:
                    allowed = scopes

                else:
                    if request is None or request.tool != name:
                        raise MCPError("permission_denied")

                    allowed = remote_grants(request)

                if required_scopes[name] not in allowed:
                    raise MCPError("permission_denied")
                if name == SNAPSHOT_TOOL:
                    parse_snapshot_input(arguments, limits)
                elif name == INFERENCE_STATUS_TOOL:
                    validate_inference_status_input(arguments)
                elif name == INFERENCE_LATEST_TOOL:
                    parse_inference_latest_input(arguments)
                elif name != CONTROL_TOOL:
                    validate_camera_input(arguments)

                now = time.monotonic_ns()
                if remote_request is None:
                    credit = min(
                        _CALL_BURST,
                        credit
                        + (now - last_admission_ns)
                        * _CALLS_PER_SECOND
                        / _NS_PER_SECOND,
                    )
                    last_admission_ns = now
                    if credit < 1:
                        delay_ms = ceil((1 - credit) * 1000 / _CALLS_PER_SECOND)
                        raise MCPError("rate_limited", retry_after_ms=delay_ms)
                    credit -= 1

                track_work = None if request is None else request.track

                image = None

                if name == SNAPSHOT_TOOL:
                    deadline_ns = now + _REQUEST_TIMEOUT_NS

                    if request is not None:
                        deadline_ns = min(deadline_ns, request.deadline_ns)

                    snapshot = await host.snapshot(
                        arguments, deadline_ns=deadline_ns, track_work=track_work
                    )
                    size = len(snapshot.jpeg)

                    if (
                        size > limits.max_jpeg_bytes
                        or 4 * ((size + 2) // 3) > limits.max_response_bytes
                    ):
                        raise MCPError("payload_too_large")
                    data = asdict(snapshot.metadata)
                    image = ImageContent(
                        type="image",
                        mime_type="image/jpeg",
                        data=base64.b64encode(snapshot.jpeg).decode("ascii"),
                    )
                elif name == CONTROL_TOOL:
                    if controls is None or telemetry is None or request is None:
                        raise MCPError("permission_denied")

                    def apply() -> dict[str, object]:
                        """Complete the audited transition off the SDK event loop."""
                        update = telemetry.apply_control(
                            lambda: controls.apply(
                                arguments,
                                lambda: CONTROL_SCOPE in remote_grants(request),
                            ),
                            requested_fields=controls.requested_fields(arguments),
                        )
                        return control_result(update, controls.policy.fields)

                    data = await host.apply_control(apply, request.track)
                elif name == "camera_status":
                    data = asdict(host.status(arguments))
                elif name == INFERENCE_STATUS_TOOL:
                    data = asdict(host.inference_status(arguments))
                elif name == INFERENCE_LATEST_TOOL:
                    data = dict(
                        await host.inference_latest(arguments, track_work=track_work)
                    )
                else:
                    data = asdict(host.capabilities(arguments))

                content: list[ContentBlock] = [
                    TextContent(type="text", text=json.dumps(data, allow_nan=False))
                ]
                if image is not None:
                    content.append(image)
                    if time.monotonic_ns() >= deadline_ns:
                        raise MCPError("request_timeout")
                return CallToolResult(
                    content=content, structured_content=data, is_error=False
                )
        except MCPError as error:
            return _tool_error(error)

    async def check_snapshot_size(
        ctx: ServerRequestContext[Any], call_next: CallNext
    ) -> HandlerResult:
        """Check the complete successful SDK response, including its actual ID."""
        result = await call_next(ctx)
        if (
            ctx.method == "tools/call"
            and ctx.params is not None
            and ctx.params.get("name") == SNAPSHOT_TOOL
            and ctx.request_id is not None
            and isinstance(result, dict)
            and result.get("isError") is False
        ):
            response = JSONRPCResponse(jsonrpc="2.0", id=ctx.request_id, result=result)
            size = len(
                response.model_dump_json(by_alias=True, exclude_unset=True).encode(
                    "utf-8"
                )
            )
            if size > limits.max_response_bytes:
                failure = _tool_error(MCPError("payload_too_large"))
                # Preserve the SDK's protocol version envelope and server metadata.
                return {
                    key: value
                    for key, value in result.items()
                    if key not in {"content", "structuredContent", "isError"}
                } | failure.model_dump(
                    include={"content", "is_error"}, by_alias=True, mode="json"
                )
        return result

    async def observe_remote_call(
        ctx: ServerRequestContext[Any], call_next: CallNext
    ) -> HandlerResult:
        """Classify SDK failures without inspecting messages or validation data."""
        audit = current_audit.get()
        try:
            return await call_next(ctx)

        except (ProtocolError, ValidationError):
            if audit is not None:
                audit.outcome = "invalid"

            raise

        except Exception:
            if audit is not None:
                audit.outcome = "failed"

            raise

    server: Server[Any] = Server(
        "imx-camera-toolkit",
        version=__version__,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )
    if remote_request is not None:
        # Replace the pinned SDK's default tracing middleware for remote calls.
        server.middleware[:] = [observe_remote_call]

    server.middleware.append(check_snapshot_size)
    return server
