"""Regression tests for the Jetson evidence export."""

import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from tests.hardware.sanitize_junit import main, sanitize


def test_redact_junit_values() -> None:
    """Preserve outcomes and escape placeholders even in mixed XML content."""
    report = b"""<testsuites><testsuite hostname="private-box" tests="2"
        failures="1" errors="0" skipped="1" time="1.230">
        <testcase name="first" time="1.200">
        <failure message="/private/path &amp; private-box">a&amp;b
        <detail/>/private/path</failure></testcase>
        <testcase name="second" time="0.030"><skipped message="missing SDK"/>
        </testcase></testsuite></testsuites>"""
    result = sanitize(report, ["/private", "/private/path", "a&b"])
    assert b'hostname="&lt;redacted&gt;"' in result
    suite = ET.fromstring(result)[0]  # noqa: S314 - static test fixture
    assert suite.attrib == {
        "hostname": "<redacted>",
        "tests": "2",
        "failures": "1",
        "errors": "0",
        "skipped": "1",
        "time": "1.230",
    }
    assert suite[0].get("time") == "1.200"
    failure = suite[0][0]
    assert failure.get("message") == "<redacted> & <redacted>"
    assert (failure.text or "").strip() == "<redacted>"
    assert failure[0].tail == "<redacted>"
    assert suite[1][0].get("message") == "missing SDK"


def test_reject_broken_or_unsafe_redactions() -> None:
    """Reject malformed input and attempts to redact metrics."""
    with pytest.raises(ET.ParseError):
        sanitize(b'<testsuite hostname="<jetson-host>"/>', [])
    with pytest.raises(ValueError, match="metrics"):
        sanitize(b'<testsuite tests="12"/>', ["12"])


def test_export_preserves_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read private values from a separate file and refuse overwrites."""
    source = tmp_path / "source.xml"
    destination = tmp_path / "export.xml"
    private = tmp_path / "private.txt"
    original = b"<testsuite><system-out>secret</system-out></testsuite>"
    source.write_bytes(original)
    private.write_text("secret\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["export", str(source), str(destination), "--redactions", str(private)],
    )
    main()
    assert source.read_bytes() == original
    assert b"secret" not in destination.read_bytes()
    with pytest.raises(FileExistsError):
        main()
