# Release candidate report

Copy this template into a private attempt directory. Start with **NO-GO**.
Only the maintainer may record GO after reviewing the
[release checklist](RELEASE_CHECKLIST.md). Keep the first failure and give
each retry a new row. A failed, skipped, blocked or undocumented required
check keeps the decision at NO-GO.

## Candidate and distribution identity

Record the designated full SHA, version, UTC, operator, reviewer, board, sensor
and ID, JetPack/L4T, power, clocks, cooling, runtime versions, resolution, FPS,
encoder and approved operator and dynamic ONNX digests. Record which digest
each measurement used.

Use the successful [Quality](../.github/workflows/quality.yml) push run for
the exact commit on develop or main. A PR merge SHA can differ from the
resulting commit. Download `distributions-<full SHA>` from that run to a
fresh directory outside the checkout. Compare all four digest lines with
the job log before using the files. Keep the run URL and attempt number.

On Linux, set `CANDIDATE_SHA` to the maintainer's full commit ID and
`DIST` to the absolute extracted directory. From the checkout root run

```bash
(
  set -euo pipefail
  : "${CANDIDATE_SHA:?}" "${DIST:?}"
  test "$(git rev-parse HEAD)" = "$CANDIDATE_SHA"
  status=$(git status --porcelain=v1)
  test -z "$status"
  cd "$DIST"
  test "$(cat revision.txt)" = "$CANDIDATE_SHA"
  sha256sum --strict --check SHA256SUMS
  sha256sum revision.txt *.whl *.tar.gz sbom.cdx.json | diff -u SHA256SUMS -
)
```

Stop installation on any mismatch. Record missing permissions or artifacts
as BLOCKED. Keep local builds separate. Install each verified archive in its
own fresh environment outside the checkout. Run the
[installation probes](MCP_COMPATIBILITY.md#installation-and-client-limits)
and checklist with base and MCP installs. Record archive digest, Python,
installed metadata and imported version, package origin relative to the
environment, SDK versions, CLI results and physical smoke results per install.

## CI review

Link each job and report. Record counts, exit status, coverage and every skip
or deselection with reason and reviewer disposition. Require at least 70%
coverage for each MCP interpreter. Core jobs run without coverage. The six host jobs exercise the checkout. The package
job probes the two archives on Python 3.12. Track additional installation
checks separately.

| Python | Core without SDK | MCP with SDK | Wheel and sdist probes |
| --- | --- | --- | --- |
| 3.10 | | | |
| 3.11 | | | |
| 3.12 | | | |

Record lock checks, Ruff, Black, mypy, audit, Quality Gate, CodeQL analysis,
CycloneDX component check and SBOM hash. Record the trusted Jetson job URL,
checked-out SHA and artifact review. If the candidate is ineligible on the
default-branch-only runner, mark it BLOCKED and label manual trials separately.

## Independent reader and clients

Reserve a working Jetson with dependencies installed and camera idle. Give
the [guide](MCP_GUIDE.md) to someone who did not write it. Start the timer
when they open it. Record UTC, reader alias, time to ready, time to opening
the saved JPEG in a viewer, assistance, unclear steps and outcome. Require
both milestones within 900 seconds total. Keep failed attempts and repeat
after guide changes. Exclude images, recordings and GIFs.

| Trial | Runtime and SDK | Negotiated revision | Tools listed and direct denials | Ready, JPEG decode and metadata | Actual rendering, assistance and result |
| --- | --- | --- | --- | --- | --- |
| Independent Python | | | | | |
| Independent Go | | | | | |
| Automated Python | | | | | |
| Automated Go | | | | | |

Compare observer defaults with snapshot opt-in. Check sequence, dimensions,
byte count and age against returned metadata. Distinguish decoding from
opening a saved file and from native client rendering. Update the
[compatibility matrix](MCP_COMPATIBILITY.md) only for observed behavior.

## Decision and evidence

| Profile | Attempt, UTC and SHA | Command or steps | Expected vs actual, exit | Verdict and evidence digest | Reviewer, blocker and next action |
| --- | --- | --- | --- | --- | --- |
| Build, CI, capture and native teardown | | | | | |
| Local clients and recovery | | | | | |
| Parity, preview, overload and soak | | | | | |
| Remote OAuth and browser | | | | | |
| Fairness, physical controls and audit | | | | | |
| Reader and compatibility | | | | | |

Split mixed profiles into individual rows. Reconcile every original and
[exported JUnit report](RELEASE_CHECKLIST.md#export-sanitized-jetson-junit-reports)
with logs and process exits, including sanitizer teardown. Record missing
reports, privacy review, Linux workstation reviewer, external archive digest
and extracted manifest verification in a separate handoff record. Keep
credentials, private paths, models, engines and binaries outside the export.

Record security review, outstanding actions, maintainer decision and UTC.
