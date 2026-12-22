"""Check native process evidence and compare private sanitizer stacks."""

import re
import sys
from collections import Counter
from pathlib import Path

PROBES = (
    "interpreter",
    "onnx-import",
    "bridge-import",
    "vendor-only",
    "capture-close",
    "instrumented-parity",
    "hardened-parity",
)
DIAGNOSTIC = re.compile(
    r"AddressSanitizer|LeakSanitizer|UndefinedBehaviorSanitizer|runtime error:"
)


def leak_stacks(log: str) -> Counter[str]:
    """Group leaked bytes by allocation stack, ignoring ASLR instruction addresses."""
    totals: Counter[str] = Counter()
    stack = re.compile(
        r"^(Direct|Indirect) leak of (\d+) byte.*allocated from:\n"
        r"((?:[ \t]+#\d+ .*\n)+)",
        re.MULTILINE,
    )
    for kind, size, frames in stack.findall(log):
        normalized = re.sub(r"^\s*#\d+ 0x[\da-f]+\s*", "", frames, flags=re.MULTILINE)
        totals[kind + " " + " <- ".join(normalized.splitlines())] += int(size)
    return totals


def compare_imports(directory: Path) -> None:
    """Write private byte deltas against the interpreter without waiving findings."""
    baseline = leak_stacks((directory / "interpreter.log").read_text(errors="replace"))
    with (directory / "import-stacks.tsv").open("x") as report:
        print("probe\tbaseline_bytes\tprobe_bytes\tdelta_bytes\tstack", file=report)
        for name in PROBES[1:3]:
            current = leak_stacks(
                (directory / f"{name}.log").read_text(errors="replace")
            )
            for key in sorted(current.keys() | baseline.keys()):
                print(
                    name,
                    baseline[key],
                    current[key],
                    current[key] - baseline[key],
                    key,
                    sep="\t",
                    file=report,
                )


def valid_loader(trace: str, asan: str, cpp: str, hardened: bool) -> bool:
    """Verify link map order, independent of reverse constructor ordering."""
    libraries = re.findall(r"file=(\S+) \[0\];\s+generating link map", trace)
    if hardened:
        return bool(libraries) and not any(
            Path(lib).name.startswith(("libasan.", "libubsan.")) for lib in libraries
        )
    return (
        asan in libraries
        and cpp in libraries
        and libraries.index(asan) < libraries.index(cpp)
    )


def verify(directory: Path, asan: str, cpp: str) -> bool:
    """Require seven clean exits and the main interpreter's loader trace per probe."""
    rows = (directory / "status.tsv").read_text().splitlines()
    passed = rows == [f"{name}\t0" for name in PROBES]
    compare_imports(directory)
    for name in PROBES:
        log = (directory / f"{name}.log").read_text(errors="replace")
        pid = int((directory / f"{name}.pid").read_text())
        trace = directory / f"{name}.loader.{pid}"
        if not trace.exists() or not valid_loader(
            trace.read_text(errors="replace"), asan, cpp, name == "hardened-parity"
        ):
            print(f"{name}: missing or unexpected loader evidence", file=sys.stderr)
            passed = False
        if DIAGNOSTIC.search(log):
            print(f"{name}: sanitizer diagnostic", file=sys.stderr)
            passed = False
    return passed


if __name__ == "__main__":
    sys.exit(0 if verify(Path(sys.argv[1]), sys.argv[2], sys.argv[3]) else 1)
