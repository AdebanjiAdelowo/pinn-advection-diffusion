"""
Isolated run directories, output protection and provenance.

New executions write into `results/<run-id>/`, where the run id holds the UTC
timestamp, the resolved device and the short git SHA. A run directory is never
reused unless `overwrite=True` is passed, and a file tracked by git (in
particular the historical results listed in HISTORICAL) can never be written,
with or without `overwrite`.
"""

import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

from device import device_info

HERE = Path(__file__).resolve().parent

# Committed results of the historical CPU experiment. Immutable.
HISTORICAL = (
    "pinn_result.png",
    "results/ab_results.csv",
    "results/ab_results.json",
    "results/ab_results_30000epochs.csv",
    "results/ab_results_30000epochs.json",
    "results/ab_seeds.png",
    "results/periodicity_mismatch.png",
)
SOURCES = ("pinn.py", "diagnostics.py", "run_ab.py", "plot_ab.py", "smoke.py", "device.py", "runs.py")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def git_state() -> dict:
    return dict(git_head=git("rev-parse", "HEAD"), git_short=git("rev-parse", "--short", "HEAD"),
                git_dirty=bool(git("status", "--porcelain")))


def provenance(requested, device) -> dict:
    """Requested/resolved device, software, hardware, git state and source hashes."""
    state = git_state()
    return dict(
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **device_info(requested, device),
        git_head=state["git_head"], git_dirty=state["git_dirty"],
        source_sha256={f: sha256(HERE / f) for f in SOURCES if (HERE / f).exists()},
    )


def new_run_id(device) -> str:
    """<UTC timestamp>_<resolved device>_<short git SHA>, with -dirty for a modified tree."""
    state = git_state()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sha = (state["git_short"] or "nogit") + ("-dirty" if state["git_dirty"] else "")
    return f"{stamp}_{torch.device(device).type}_{sha}"


def is_tracked(path) -> bool:
    """True for a historical result or any other file tracked by git in this repository."""
    path = Path(path).resolve()
    try:
        rel = path.relative_to(HERE).as_posix()
    except ValueError:
        return False
    if rel in HISTORICAL:
        return True
    try:
        return subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=HERE,
                              capture_output=True).returncode == 0
    except OSError:
        return False


def safe_output_path(path, overwrite: bool = False) -> Path:
    """Return `path` if it may be written. Tracked files are refused unconditionally."""
    path = Path(path)
    if is_tracked(path):
        raise PermissionError(f"refusing to write {path}: it is a tracked file of this repository "
                              "(historical results are immutable; choose another path)")
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path}; pass --overwrite to replace it")
    return path


def make_run_dir(device, root="results", run_id: str | None = None, overwrite: bool = False) -> Path:
    """Create and return `<root>/<run-id>/`. An existing run is refused unless `overwrite`."""
    run_id = run_id or new_run_id(device)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
        raise ValueError(f"invalid run id {run_id!r}: use letters, digits, '.', '_' and '-'")
    run_dir = Path(root) / run_id
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"run directory {run_dir} already exists; choose another --run-id "
                                  "or pass --overwrite to replace its contents")
        if any(is_tracked(p) for p in run_dir.rglob("*") if p.is_file()):
            raise PermissionError(f"refusing to overwrite {run_dir}: it contains tracked files")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_json(path, obj, overwrite: bool = False) -> Path:
    path = safe_output_path(path, overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))
    return path
