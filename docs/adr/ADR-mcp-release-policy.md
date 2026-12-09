# MCP ADR — Compatibility evidence for releases

**Decision.** Publish support per measured combination in the [compatibility matrix](../MCP_COMPATIBILITY.md). Each verified entry identifies the environment, server and client versions, transport, protocol, hosting mode, features exercised and a reproducible evidence record. Tie physical results to the tested source revision or artifact. Keep historical results dated when a candidate changes.

| Change | Evidence to refresh before updating a verified row |
| --- | --- |
| Python range, SDK pin, protocol or transport | Build and install the wheel and sdist, check SDK-free imports and CLI help, then exercise discovery, grants, tool calls, errors, cancellation, shutdown and relaunch with the pinned SDK and an independent client. Repeat the packaged smoke on the target Jetson. |
| Client, launcher or UI | Record client and runtime versions, verify pipe compatibility, discover and call the tools, decode a JPEG and compare its metadata. Verify display in the actual UI before claiming rendering support. |
| JetPack/L4T, interpreter, sensor or capture backend | Record board, image, Python, sensor/ID, mode, resolution and FPS. Repeat physical capture, capabilities, snapshot timing and payload checks on the advertised backend. Record expected rejections and the matched performance trials. |
| Inference or remote deployment | Add feature-specific rows after the applicable parity, sustained-load and soak gates or authenticated second-machine TLS and isolation gates pass. Link the candidate's report and record skips and failures. |

The release maintainer updates the matrix alongside the affected guide and candidate checklist. [Packaged and physical release checks](../RELEASE_CHECKLIST.md#mcp-release-gates)
