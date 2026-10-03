"""Shared fixtures."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def cpu_smoke(tmp_path_factory):
    """One real run of the standard smoke test (seed 42, 200 iterations) on CPU: (summary, run dir)."""
    import smoke

    root = tmp_path_factory.mktemp("smoke")
    summary = smoke.main(["--epochs", "200", "--results-root", str(root), "--run-id", "smoke_01"])
    return json.loads(json.dumps(summary)), root / "smoke_01"
