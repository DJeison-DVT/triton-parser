"""
conftest.py — Build the parser binary before running tests.
"""
import subprocess
import os
import pytest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PARSER_DIR = os.path.dirname(TESTS_DIR)
PARSER_BIN = os.path.join(PARSER_DIR, "triton_parser")


def pytest_configure(config):
    """Ensure the parser binary is built before any test runs."""
    if not os.path.isfile(PARSER_BIN):
        print("Building parser...")
        result = subprocess.run(
            ["make", "-C", PARSER_DIR],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            pytest.exit(f"Failed to build parser:\n{result.stderr}")
