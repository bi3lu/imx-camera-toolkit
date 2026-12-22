"""Host regression tests for Jetson resource ownership and process evidence."""

import shutil
import subprocess
from pathlib import Path

import pytest

from tests.hardware.native_teardown import PROBES, leak_stacks, verify


def test_surface_constructor_unwinds_acquired_resources(tmp_path: Path) -> None:
    """Inject failures at each ownership boundary without requiring JetPack."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++17 compiler unavailable")
    binary = tmp_path / "surface"
    subprocess.run(  # noqa: S603
        [
            compiler,
            "-std=c++17",
            "-Inative/src",
            "tests/unit/nvmm_surface_test.cpp",
            "-o",
            str(binary),
        ],
        check=True,
        timeout=30,
    )
    subprocess.run([str(binary)], check=True, timeout=5)  # noqa: S603


def test_stack_comparison_keeps_relative_offsets() -> None:
    """Combine ASLR variants while retaining distinct allocation sites."""

    def leak(address: str, offset: str) -> str:
        return (
            "Direct leak of 32 byte(s) in 1 object(s) allocated from:\n"
            f"    #0 {address} in malloc (lib.so+{offset})\n\n"
        )

    stacks = leak_stacks(
        leak("0x111", "0x1") + leak("0x222", "0x1") + leak("0x333", "0x2")
    )
    assert sorted(stacks.values()) == [32, 64]


@pytest.mark.parametrize(
    "fault", ["clean", "exit", "missing", "order", "preload", "leak", "ubsan", "child"]
)
def test_matrix_requires_clean_process_exit(tmp_path: Path, fault: str) -> None:
    """Reject partial runs and sanitizer errors even when assertions passed."""
    asan, cpp = "/lib/libasan.so.6", "/lib/libstdc++.so.6"
    rows = []
    for name in PROBES:
        failed = fault == "exit" and name == "instrumented-parity"
        if fault != "missing" or name != "vendor-only":
            rows.append(f"{name}\t{int(failed)}\n")
        log = ""
        if name == "bridge-import":
            if fault == "leak":
                log = "ERROR: LeakSanitizer: detected memory leaks"
            if fault == "ubsan":
                log = "runtime error: overflow"
        (tmp_path / f"{name}.log").write_text(log)
        (tmp_path / f"{name}.pid").write_text("123")
        libraries = [asan, cpp]
        if name == "hardened-parity" and fault != "preload":
            libraries = [cpp]
        if name == "interpreter" and fault == "order":
            libraries.reverse()
        pid = 124 if name == "capture-close" and fault == "child" else 123
        (tmp_path / f"{name}.loader.{pid}").write_text(
            "".join(
                f"  123: file={lib} [0];  generating link map\n" for lib in libraries
            )
        )
    (tmp_path / "status.tsv").write_text("".join(rows))
    assert verify(tmp_path, asan, cpp) is (fault == "clean")
