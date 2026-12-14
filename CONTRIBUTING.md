# Contributing to IMX Camera Toolkit

Thank you for helping improve IMX Camera Toolkit. Contributions to code, tests, documentation, hardware compatibility reports and reproducible benchmarks are welcome.

Read the [Code of Conduct](CODE_OF_CONDUCT.md) and the [engineering guide](AGENTS.md). Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## Before you start

- Search existing issues and pull requests before opening a new one.
- Discuss substantial changes to public APIs, capture or transport architecture, MCP permissions, dependencies or hardware support in an issue before implementing them.
- Keep changes focused. Avoid unrelated formatting, dependency upgrades and speculative refactors.
- Use English for issues, pull requests, code and documentation.

## Development workflow

`main` contains stable releases; `develop` integrates changes for future releases. External contributions should target `develop`. Fork the repository, clone your fork and create a topic branch from upstream `develop`:

```bash
git clone https://github.com/<your-username>/imx-camera-toolkit.git
cd imx-camera-toolkit
git remote add upstream https://github.com/bi3lu/imx-camera-toolkit.git
git fetch upstream
git switch -c feat/my-change upstream/develop
```

Use descriptive branches such as `feat/`, `fix/`, `docs/`, `refactor/`, `test/` or `ci/`. Write Conventional Commit-style messages, for example `fix(mcp): handle disconnected clients`.

```bash
git add <changed-files>
git diff --cached --check
git commit -m "fix(mcp): handle disconnected clients"
git push -u origin HEAD
```

Open a pull request from your fork to upstream `develop`. Explain the problem, the change, how it was validated and any limitations. Maintainers control merging and releases; contributors do not need direct write access. Feature PRs normally use squash merge; release PRs from `develop` to `main` use merge commits.

## Local development and checks

Use Python 3.10–3.12 and `uv`. Run commands from the repository root. On a workstation (without Jetson hardware):

```bash
uv sync --frozen --extra preview --group dev
uv lock --check
uv run --no-sync ruff check .
uv run --no-sync black --check .
uv run --no-sync mypy imx_camera_toolkit tests
uv run --no-sync pytest tests/unit tests/integration -m "not hardware and not benchmark"
uv audit --frozen
```

For MCP changes, also run the MCP-enabled checks:

```bash
uv sync --frozen --extra preview --extra mcp --group dev
uv run --no-sync mypy imx_camera_toolkit tests
uv run --no-sync pytest tests/unit tests/integration -m "not hardware and not benchmark" --cov=imx_camera_toolkit/_internal --cov-report=term-missing --cov-fail-under=70
```

CI checks Python 3.10–3.12 with core and MCP profiles, linting, formatting, strict typing, dependency auditing, package builds and validation. CodeQL is evaluated separately. Hardware tests and benchmarks are opt-in. See the [release checklist](docs/RELEASE_CHECKLIST.md) and [documentation index](docs/README.md).

On Jetson, retain JetPack-provided CUDA, TensorRT, GStreamer and OpenCV; use a virtual environment with access to system packages. Do not replace system OpenCV with a PyPI build. Follow the engineering and deployment guides.

## Engineering expectations

- Maintain Python 3.10 compatibility, strict mypy typing, Ruff, Black and English Google-style docstrings. Avoid unnecessary `Any`, type ignores and lint suppressions.
- Keep public APIs stable and optional integrations lazy; update namespace tests, documentation and examples for public API changes.
- Preserve CPU/GPU buffer ownership, bounded queues and waits, independent consumer behavior and deterministic resource cleanup.
- Keep security settings fail-closed, least-privilege scopes intact and credentials out of source, logs and URLs. Do not bypass authentication, tool allowlists or security checks for convenience.
- Keep model-specific decoding, NMS and tracking in applications rather than adding them to the toolkit core.
- Add regression tests for bug fixes and tests for new behavior. Do not weaken existing tests or coverage simply to pass CI.
- Pin new GitHub Actions to full commit SHAs; justify new dependencies and update the lockfile where applicable.

## Hardware and performance evidence

Hardware access is not required for all contributions. Use deterministic test doubles when appropriate and explicitly state tests that were not run. Do not claim compatibility or performance improvements without relevant physical measurements. Include the commit SHA, Jetson model, sensor, JetPack/L4T, camera resolution and FPS, power mode, runtime versions and reproducible commands. For performance claims, include baseline and changed measurements, conditions and limitations. Do not upload proprietary model weights, executable engine caches, secrets or private camera footage.

## AI-assisted contributions

AI coding tools and agents are welcome. The human contributor remains responsible for correctness, security, maintainability, provenance and licensing. Review and understand the entire change; verify generated code and claims, and provide genuine test evidence. Disclose material AI assistance in the pull request and explain what was manually verified. Do not include private prompts, credentials or other sensitive data. Unreviewed generated changes, fabricated results, bulk low-quality submissions and attempts to bypass project safeguards may be rejected.

## License

By submitting a contribution, you confirm that you have the right to submit it and agree to license it under the repository's [MIT License](LICENSE). Identify third-party material, its source and applicable license; preserve required notices. Do not submit code you are not authorized to redistribute.
