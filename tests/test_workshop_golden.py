"""Deliver does not change: the golden test of jev/design/KIT.md section 7.

The test runs tests/workshop_golden.py against the package qwm of commit 224ed82 (the code of the
baseline runs) and against the package of this repository, and compares the hashes.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

BASELINE = "224ed82"
REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "tests" / "workshop_golden.py"


def _extract_baseline(dest: Path) -> None:
    try:
        archive = subprocess.run(
            ["git", "-C", str(REPO), "archive", BASELINE, "qwm"], check=True, capture_output=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", b"") or b""
        pytest.fail(
            f"git archive of commit {BASELINE} failed: {error} {detail.decode(errors='replace')}. "
            "The golden test needs git and the full history. Fetch the history (no shallow clone) and run again."
        )
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter="data")


def _run(pythonpath: Path, cwd: Path) -> tuple[str, list[str]]:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONPATH=str(pythonpath))
    done = subprocess.run([sys.executable, str(SCRIPT)], cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, f"The golden script failed with PYTHONPATH={pythonpath}:\n{done.stderr[-3000:]}"
    lines = done.stdout.splitlines()
    where = [line.split(" ", 1)[1] for line in lines if line.startswith("QWM ")]
    cases = [line for line in lines if line.startswith("CASE ")]
    assert len(where) == 1, f"The golden script printed no package folder:\n{done.stdout}"
    return where[0], cases


def test_deliver_gives_the_tensors_of_the_baseline(tmp_path: Path) -> None:
    old = tmp_path / "baseline"
    old.mkdir()
    _extract_baseline(old)
    old_where, old_cases = _run(old, tmp_path)
    new_where, new_cases = _run(REPO, tmp_path)
    assert Path(old_where) == old / "qwm", f"The baseline run imported qwm from {old_where}."
    assert Path(new_where) == REPO / "qwm", f"The new run imported qwm from {new_where}."
    assert len(old_cases) == 15, f"Expected 15 cases, got {len(old_cases)}."
    differ = [f"{a} != {b}" for a, b in zip(old_cases, new_cases) if a != b]
    assert old_cases == new_cases and not differ, "Deliver changed:\n" + "\n".join(differ)
