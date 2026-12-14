# Security Policy

## Supported versions

IMX Camera Toolkit is currently under active development. Security fixes are prioritized for the latest stable version published on [PyPI](https://pypi.org/project/imx-camera-toolkit/). Earlier releases are not guaranteed to receive backports. The `develop` branch is pre-release code and should not be treated as a supported production release. Reports against any version are welcome.

## Reporting a vulnerability

Use [GitHub private vulnerability reporting](https://github.com/bi3lu/imx-camera-toolkit/security/advisories/new), or navigate to **Security → Advisories → Report a vulnerability**. Do not disclose suspected vulnerabilities through public issues, discussions or pull requests before coordinating with the maintainer.

Include the affected version or commit, component, deployment configuration, prerequisites, impact and reproducible steps. Include sanitized logs or a minimal proof of concept when useful. Never send live credentials, private keys, sensitive footage or personal data. For suspected exposed credentials, revoke or rotate them immediately.

The maintainer will review reports on a best-effort basis, coordinate remediation and disclosure, and publish an advisory when appropriate. No fixed response time, bounty or service-level agreement is promised. Please allow reasonable time for investigation and coordinate public disclosure with the maintainer.

## Scope and safe testing

Relevant areas include MCP tool authorization and transport, camera controls, browser preview and streaming, input validation, native memory handling, model and engine integrity, dependency and release security, and leakage of credentials or camera data. Test only systems and data you own or are explicitly authorized to test. Avoid disrupting services, accessing others' data, or endangering physical equipment.

## Deployment guidance

- Keep JetPack, system packages and toolkit dependencies updated.
- Keep development listeners local; use the documented authenticated, scoped and TLS-protected deployment for remote access.
- Grant only necessary MCP and preview permissions. Keep camera controls and sensitive operations explicitly authorized.
- Treat untrusted models and serialized TensorRT engines as security-sensitive; do not load untrusted engine caches.
- Keep tokens, model signing keys and private data outside source control and logs.

See the [MCP deployment security guide](docs/MCP_SECURITY.md), [MCP compatibility matrix](docs/MCP_COMPATIBILITY.md), and [release checklist](docs/RELEASE_CHECKLIST.md) for deployment assumptions and actual validation evidence. Do not assume that an experimental or unverified deployment profile is production-ready.

The toolkit is not a certified safety controller. Applications interacting with physical equipment must implement independent safety mechanisms and validate their own deployment.
