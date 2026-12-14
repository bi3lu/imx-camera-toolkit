# Project Governance

IMX Camera Toolkit is an independent, maintainer-led open-source project distributed under the MIT License.

## Roles and authority

The current maintainer is [@bi3lu](https://github.com/bi3lu). The maintainer is responsible for project scope, architectural decisions, access control, security triage, pull request acceptance and official releases. Contributors may propose changes, report issues, review code and participate in public discussions without receiving direct repository access.

Repository write, merge and release authority is granted explicitly and may be revoked. Contributions alone do not confer administrative privileges. `main` and `develop` are protected; only authorized maintainers merge changes into them under the configured rules. Releases are cut from `main` by authorized maintainers.

## Decision-making

Routine changes are discussed in issues or pull requests. Significant architecture, API or security decisions should include rationale and alternatives, with an architectural decision record where appropriate. The maintainer seeks constructive input and makes the final decision when consensus is not possible. Acceptance depends on scope, correctness, maintainability, security and validation evidence rather than the number of submitted changes.

## Release and security policy

Changes integrate into `develop` before a release PR to `main`. Required CI checks and applicable hardware release gates must be reviewed before making release claims. See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and the [release checklist](docs/RELEASE_CHECKLIST.md). Sensitive security matters are handled privately.

## Changes to governance

Governance changes are proposed through pull requests and require maintainer approval. This policy may evolve as the project grows. The MIT License continues to govern use and redistribution of the software.
