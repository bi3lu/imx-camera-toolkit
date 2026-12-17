"""Export trusted pytest JUnit reports with XML-safe redactions."""

import argparse
import re
from pathlib import Path
from xml.etree import ElementTree as ET


def sanitize(report: bytes, literals: list[str]) -> bytes:
    """Mask suite hostnames and operator-supplied literals in parsed XML values.

    Args:
        report: Well-formed JUnit XML from a trusted local pytest run.
        literals: Private strings to remove, including paths and credentials.

    Returns:
        UTF-8 XML with escaped placeholders and unchanged pytest counters and times.

    Raises:
        ValueError: If the input is not a pytest report or a replacement is unsafe.
        ET.ParseError: If the input is malformed.
    """
    if "<!DOCTYPE" in report.decode("utf-8"):
        raise ValueError("Unexpected DTD in pytest report")
    root = ET.fromstring(report)  # noqa: S314 - trusted local pytest output
    suites = list(root.iter("testsuite"))
    if not suites:
        raise ValueError("Expected a JUnit test suite")
    private = set(literals)
    private.update(s.get("hostname", "") for s in suites)
    private.discard("")
    pattern = re.compile(
        "|".join(map(re.escape, sorted(private, key=len, reverse=True)))
    )

    def redact(value: str) -> str:
        """Replace overlapping literals longest first."""
        return pattern.sub("<redacted>", value) if private else value

    for element in root.iter():
        for key, value in element.items():
            if key in {"tests", "errors", "failures", "skipped", "time", "timestamp"}:
                if redact(value) != value:
                    raise ValueError("Redaction conflicts with JUnit metrics")
            else:
                element.set(key, redact(value))
        if element.text:
            element.text = redact(element.text)
        if element.tail:
            element.tail = redact(element.tail)

    output: bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    parsed = ET.fromstring(output)  # noqa: S314 - serialized above
    for node in parsed.iter():
        for field in [*node.attrib.values(), node.text, node.tail]:
            if private and field and pattern.search(field):
                raise ValueError("Private value remains after redaction")
    return output


def main() -> None:
    """Write one new report without overwriting existing evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--redactions", type=Path, required=True)
    args = parser.parse_args()
    literals = args.redactions.read_text(encoding="utf-8").splitlines()
    output = sanitize(args.source.read_bytes(), literals)
    with args.destination.open("xb") as destination:
        destination.write(output)


if __name__ == "__main__":
    main()
