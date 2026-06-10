"""
test_parser.py — Data-driven test harness for the Triton syntax analyzer.

Run:
    pytest test_parser.py -v                    (all tests)
    pytest test_parser.py -k "curated" -v       (curated only)
    pytest test_parser.py -k "adversarial" -v   (adversarial only)
    pytest test_parser.py -k "custom" -v        (custom cases)
    pytest test_parser.py -k "Summary" -v -s    (pass rate summaries)
"""
import subprocess
import tempfile
import os
import json
import pytest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PARSER_DIR = os.path.dirname(TESTS_DIR)
PARSER_BIN = os.path.join(PARSER_DIR, "triton_parser")
PROJECT_DIR = os.path.dirname(PARSER_DIR)
CASES_PATH = os.path.join(TESTS_DIR, "test_cases.jsonl")
CURATED_PATH = os.path.join(PROJECT_DIR, "curated_100.jsonl")
ADVERSARIAL_PATH = os.path.join(PROJECT_DIR, "adversarial_100.jsonl")


def run_parser(code):
    """Write code to a temp file, run triton_parser, return (stdout, stderr, returncode)."""
    fd, tmppath = tempfile.mkstemp(suffix=".triton", dir=TESTS_DIR)
    try:
        with os.fdopen(fd, "w", newline="\n") as f:
            f.write(code)
        result = subprocess.run(
            [PARSER_BIN, tmppath],
            capture_output=True, text=True, timeout=10
        )
        return result.stdout, result.stderr, result.returncode
    finally:
        os.unlink(tmppath)


def parse_sym_types(stdout):
    """Extract identifier -> type mapping from the Identifier Table output."""
    types = {}
    lines = stdout.splitlines()
    in_section = False
    past_sep = False
    for line in lines:
        if "Identifier Table" in line:
            in_section = True
            past_sep = False
            continue
        if in_section and line.startswith("------"):
            past_sep = True
            continue
        if in_section and past_sep:
            if line.strip() == "" or line.startswith("---") or line.startswith("==="):
                break
            parts = line.split()
            if len(parts) >= 3:
                lexeme = parts[1]
                sym_type = parts[3] if len(parts) >= 4 else ""
                types[lexeme] = sym_type
    return types


def load_jsonl(path):
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


if os.path.isfile(CURATED_PATH):
    _curated = load_jsonl(CURATED_PATH)
else:
    _curated = []

if os.path.isfile(ADVERSARIAL_PATH):
    _adversarial = load_jsonl(ADVERSARIAL_PATH)
else:
    _adversarial = []

if os.path.isfile(CASES_PATH):
    _custom = load_jsonl(CASES_PATH)
else:
    _custom = []


@pytest.mark.parametrize(
    "kernel",
    _curated,
    ids=[k.get("function_name", f"curated_{i}") for i, k in enumerate(_curated)],
)
def test_curated_kernel_accepted(kernel):
    code = kernel["kernel_code"]
    stdout, stderr, rc = run_parser(code)
    assert rc == 0, f"Parser rejected valid kernel.\nstderr:\n{stderr}\nstdout:\n{stdout}"


@pytest.mark.parametrize(
    "kernel",
    _adversarial,
    ids=[k.get("id", f"adversarial_{i}") for i, k in enumerate(_adversarial)],
)
def test_adversarial_kernel_rejected(kernel):
    code = kernel["kernel_code"]
    stdout, stderr, rc = run_parser(code)
    assert rc != 0, (
        f"Parser accepted invalid kernel ({kernel.get('id','?')}: "
        f"{kernel.get('error_description','')}).\nstdout:\n{stdout}"
    )


@pytest.mark.parametrize(
    "case",
    _custom,
    ids=[c.get("id", f"custom_{i}") for i, c in enumerate(_custom)],
)
def test_custom_case(case):
    code = case["input"]
    stdout, stderr, rc = run_parser(code)

    if case.get("expect_valid", True):
        assert rc == 0, f"Expected valid but parser failed.\nstderr:\n{stderr}"
    else:
        assert rc != 0, f"Expected invalid but parser accepted.\nstdout:\n{stdout}"

    if case.get("has_errors") is True:
        assert "Error" in stderr, f"Expected error in stderr.\nstderr:\n{stderr}"
    elif case.get("has_errors") is False:
        assert "Error" not in stderr, f"Unexpected error in stderr.\nstderr:\n{stderr}"

    if "sym_types" in case:
        actual = parse_sym_types(stdout)
        for name, expected_type in case["sym_types"].items():
            assert actual.get(name) == expected_type, (
                f"Symbol '{name}': expected type '{expected_type}', "
                f"got '{actual.get(name, '<missing>')}'"
            )


class TestParserSummary:
    def test_curated_pass_rate(self):
        if not _curated:
            pytest.skip("curated_100.jsonl not found")
        failures = []
        for k in _curated:
            _, stderr, rc = run_parser(k["kernel_code"])
            if rc != 0:
                failures.append(k.get("function_name", "?"))
        rate = (len(_curated) - len(failures)) / len(_curated) * 100
        print(f"\nCurated pass rate: {rate:.1f}% ({len(_curated)-len(failures)}/{len(_curated)})")
        if failures:
            print(f"Failures: {failures[:10]}")
        assert len(failures) == 0, f"{len(failures)} curated kernels failed"

    def test_adversarial_reject_rate(self):
        if not _adversarial:
            pytest.skip("adversarial_100.jsonl not found")
        escapes = []
        for k in _adversarial:
            _, _, rc = run_parser(k["kernel_code"])
            if rc == 0:
                escapes.append(k.get("id", "?"))
        rate = (len(_adversarial) - len(escapes)) / len(_adversarial) * 100
        print(f"\nAdversarial reject rate: {rate:.1f}% ({len(_adversarial)-len(escapes)}/{len(_adversarial)})")
        if escapes:
            print(f"Escapes: {escapes[:10]}")
        assert len(escapes) == 0, f"{len(escapes)} adversarial kernels escaped"
