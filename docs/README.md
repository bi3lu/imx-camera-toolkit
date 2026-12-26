# Documentation

The documentation is organized by task. Start with the deployment guide when
bringing up a camera or inference model on a Jetson, and use the architecture
guide when choosing between CPU, GPU, MJPEG, WebRTC, and HLS paths.

| Document | Audience | Purpose |
| --- | --- | --- |
| [GPU Camera and YOLO deployment guide](GPU_CAMERA_YOLO_GUIDE.md) | Application and deployment engineers | Prepare JetPack 6.2.3, validate an IMX sensor, export YOLO, build CUDA interop, run the GPU-first example, and deploy it in field mode. |
| [CPU, GPU, and browser mode guide](GPU_PATH_GUIDE.md) | Developers and architects | Select the correct memory path and understand TensorRT cache, browser transport, and benchmark contracts. |
| [CPU/GPU release checklist](RELEASE_CHECKLIST.md) | Maintainers | Run host, Jetson, packaging, security, and release gates. |
| [Release candidate report](release-candidate-report.md) | Release reviewers | Verify CI artifacts and record independent Jetson trials. |
| [MCP compatibility matrix](MCP_COMPATIBILITY.md) | Operators and client integrators | Choose a tested interpreter, client and Jetson configuration. |
| [Local MCP camera observer guide](MCP_GUIDE.md) | Client integrators | Use the example to read camera status and save a JPEG over local stdio. |
| [Local MCP demo](mcp/local-demo.md) | Client integrators | Reproduce the README replay and view the shared CPU camera while requesting a snapshot. |
| [Embedded TensorRT and MCP example](MCP_GUIDE.md#serve-tensorrt-and-production-preview-from-one-jetson-camera) | Application integrators | Run mapped inference and browser preview from one Jetson capture. |
| [MCP Python SDK runtime ADR](adr/ADR-mcp-python-sdk-runtime.md) | Maintainers | Review the selected runtime and reproduce the SDK comparison. |
| [Local MCP validation on Jetson](mcp/jetson-validation.md) | Maintainers and client integrators | Review physical runtime evidence, the matched benchmarks and outstanding release checks. |
| [Local MCP reconnect soak](mcp/reconnect-soak.md) | Release maintainers | Measure capture recovery, repeated client cleanup and resource growth. |
| [Jetson MCP inference validation](mcp/jetson-inference-validation.md) | Maintainers | Run TensorRT parity, the shared demo, matched performance trials, and the soak check. |
| [MCP tool contracts](mcp/README.md) | Adapter and transport developers | Implement the camera tools against shared schemas and fixtures. |
| [Local MCP installation and launch](mcp/README.md#local-stdio-launch) | Client integrators | Install the optional runtime and configure the local stdio command. |
| [MCP camera ownership ADR](adr/ADR-mcp-camera-ownership.md) | Application and transport developers | Bind one primary camera and coordinate host readiness, cancellation, and shutdown. |
| [MCP threat model and access policy](adr/ADR-mcp-threat-model-and-access-policy.md) | Maintainers and integrators | Review local and remote trust boundaries, tool scopes, and security acceptance tests. |
| [Local MCP SDK and transport ADR](adr/ADR-mcp-local-sdk-and-transport.md) | Maintainers and client integrators | Reproduce the versioned stdio profile, protocol errors, snapshot exchange and shutdown behavior. |
| [Remote live camera controls](mcp/README.md#remote-live-camera-controls) | Application owners | Configure operator write ranges, cooldown and audit for a shared camera. |
| [Remote MCP security review](mcp/remote-security-review.md) | Release maintainers | Check control evidence and open deployment gates before enabling remote access. |
| [Remote MCP validation report](mcp/remote-validation-report.md) | Deployment operators and reviewers | Record identity, load, reconnect, physical writes and audit evidence per attempt. |
| [Remote MCP TLS deployment](MCP_SECURITY.md) | Operators | Provision the private socket and TLS proxy and verify a scoped call from a second machine. |
| [Remote MCP OAuth ADR](adr/ADR-mcp-remote-oauth.md) | Maintainers and deployment engineers | Review the resource-server contract and the issuer and client verification required before deployment. |
| [Remote MCP audit and telemetry](mcp/remote-audit.md) | Maintainers and deployment engineers | Correlate requests and configure local logging, retention, and control audit. |
| [Bounded MCP JPEG snapshots](adr/ADR-mcp-bounded-jpeg-snapshots.md) | Maintainers and integrators | Review fixed preview sources, acquisition timing, and snapshot verification. |

Component-specific details remain next to their implementations:

- [camera capture](../imx_camera_toolkit/_internal/camera/README.md);
- [GPU inference](../imx_camera_toolkit/_internal/inference/README.md);
- [latest-frame consumers](../imx_camera_toolkit/_internal/consumers/README.md);
- [production WebRTC/HLS preview](../imx_camera_toolkit/_internal/production_preview/README.md);
- [camera control](../imx_camera_toolkit/_internal/camera_control/README.md);
- [HTTP API](../imx_camera_toolkit/_internal/api/README.md).

The root [README](../README.md) is the project overview and public API
reference. It should link to detailed guides instead of duplicating their
step-by-step deployment procedures.
