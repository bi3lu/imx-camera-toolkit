# MCP compatibility matrix

For local capture, use the JetPack system interpreter with system packages enabled and install the toolkit's `mcp` extra. The physical result below comes from the November 25, 2026 run at revision `0a22d91a6f5f36e2d1264859e0dbd4cc7e3335cb`. Its wheel and sdist identify as `0.8.3`. Use that revision to reproduce the baseline and record fresh evidence for a release candidate. [Jetson setup and observer commands](MCP_GUIDE.md#set-up-on-jetson) · [Physical validation procedure](adr/ADR-mcp-python-sdk-runtime.md#validate-on-jetson-orin-nano-super)

## Verified local configurations

The core package supports CPython 3.10–3.12 without an MCP dependency. For the local MCP profile, the server runs Python SDK and `mcp-types` 2.3.0 in the camera owner's process. Clients launch it over private POSIX stdio pipes and negotiate revision `2026-07-28`. [Packaging](../pyproject.toml) · [Local transport decision](adr/ADR-mcp-local-sdk-and-transport.md)

| Environment and server Python | Host and client | Features verified | Evidence and reproduction |
| --- | --- | --- | --- |
| Physical Jetson Orin Nano Super, JetPack 6.2.3 / L4T 36.5.2, CPython 3.10.12 | Installed CPU CLI, Python SDK 2.3.0 and Go SDK 1.8.0 | Both clients discovered the server, listed tools and decoded a 1280×720 JPEG with matching metadata from IMX219-77 on Argus sensor ID 0. Base wheel and sdist imports and CLI help also passed. | [Physical report](mcp/jetson-validation.md#runtime-protocol-and-camera-behavior) · [Observer guide](MCP_GUIDE.md#run-the-example-on-jetson) |
| Same physical Jetson, sensor and interpreter | Embedded camera host fixture | CPU BGR and GPU NV12/NVMM status and capabilities, capture restart and borrowed-source cleanup. CPU snapshots included acquisition age. The built-in GPU JPEG branch served HTTP preview and returned `timing_unavailable` for MCP snapshots. | [Embedded checks](mcp/jetson-validation.md#runtime-protocol-and-camera-behavior) |
| Workstation, macOS ARM64, CPython 3.10.20, 3.11.13 and 3.12.0 | Synthetic camera host, Python SDK 2.3.0 and raw JSON-RPC checks | Core-only imports, discovery, three camera tools, JPEG and metadata, limits, cancellation, EOF, relaunch and revision retry. | [Core install checks](adr/ADR-mcp-python-sdk-runtime.md#workstation-evidence) · [Host protocol cases](adr/ADR-mcp-local-sdk-and-transport.md#synthetic-camera-host-results) |
| Same workstation and three interpreters | Synthetic camera host, Go SDK 1.8.0 on Go 1.26.11 | Discovery and all three camera calls passed. Go decoded the 1×1 JPEG and verified that JSON text and structured metadata agreed. | [Go probe and commands](adr/ADR-mcp-local-sdk-and-transport.md#synthetic-camera-host-results) |

## Installation and client limits

- For Python below 3.10 or from 3.13 onward, select an interpreter in the toolkit's declared range. On Jetson, 3.11 and 3.12 still need physical validation with the target image's bindings. Use its tested system Python 3.10.12 on the configuration above. If the CLI reports a missing SDK, install the locked optional runtime in the same environment with `uv sync --frozen --no-dev --extra mcp`. [Runtime decision](adr/ADR-mcp-python-sdk-runtime.md#runtime-decision) · [Local installation](MCP_GUIDE.md#set-up-on-jetson)
- SDK 1.30.0 and the `2025-11-25` handshake have spike evidence only. Use the pinned extra and a client supporting modern discovery for the packaged profile. A client requesting an unknown revision can retry discovery with the supported revision from the error. [Version and retry evidence](adr/ADR-mcp-local-sdk-and-transport.md#workstation-interoperability-evidence)
- TypeScript SDK 2.4.0 with its built-in stdio launcher on Node.js 26.7.0 and macOS ARM64 supplied socket descriptors. Discovery closed before negotiation on server Python 3.10.20. Use a tested Python or Go launcher with private pipes. [Transport probe](adr/ADR-mcp-local-sdk-and-transport.md#synthetic-camera-host-results)
- Desktop UI rendering is unverified. A client must decode the image block and expose the accompanying metadata to show both. For a client-independent check, the Python observer saves the JPEG and prints dimensions, size, sequence and age. [Snapshot example](MCP_GUIDE.md#run-the-example-on-jetson)

## Pending configurations

Physical TensorRT/ONNX parity and capture trials with status traffic have baseline results. The cached inference tools, combined preview workload and soak need their own Jetson evidence before they gain a verified row. Remote Streamable HTTP also awaits the deployment issuer, TLS/VPN and Jetson checks. Other JetPack images, sensors and client UIs require measurements on their own configurations. [Baseline trials](mcp/jetson-validation.md#matched-performance-trials) · [Inference procedure](mcp/jetson-inference-validation.md) · [Remote release gates](mcp/remote-security-review.md) · [Compatibility release policy](adr/ADR-mcp-release-policy.md)
