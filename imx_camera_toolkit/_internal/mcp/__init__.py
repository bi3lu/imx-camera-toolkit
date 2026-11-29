"""Transport-independent domain logic for MCP tools."""

from importlib.metadata import version

SDK_VERSION = "2.3.0"


def require_sdk_version() -> None:
    """Reject an absent or incompatible optional local SDK before startup."""
    if version("mcp") != SDK_VERSION or version("mcp-types") != SDK_VERSION:
        raise ImportError(f"MCP requires mcp and mcp-types {SDK_VERSION}")
