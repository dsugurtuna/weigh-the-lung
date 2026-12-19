"""Rerun the raw image analysis from the saved tables and compare the result.

The script and its input tables are copied to a temporary folder first, so the
files in the repository are never touched. No downloads are needed.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
STUDY = REPO / "voxel_study"


def flatten(node, prefix=""):
    """Turn nested JSON into (path, value) pairs."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from flatten(value, f"{prefix}/{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from flatten(value, f"{prefix}[{index}]")
    else:
        yield prefix, node


def same_number(got: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    return math.isclose(got, want, rel_tol=1e-6, abs_tol=1e-9)


def test_voxel_summary_reproduces(tmp_path):
    work = tmp_path / "voxel_study"
    work.mkdir()
    shutil.copy(STUDY / "analyze_and_plot.py", work)
    shutil.copytree(STUDY / "data", work / "data")

    done = subprocess.run(
        [sys.executable, "analyze_and_plot.py"],
        cwd=work, capture_output=True, text=True,
    )
    assert done.returncode == 0, done.stderr

    saved = dict(flatten(json.loads((STUDY / "voxel_summary.json").read_text())))
    fresh = dict(flatten(json.loads((work / "voxel_summary.json").read_text())))

    assert fresh.keys() == saved.keys()
    assert len(saved) > 3000

    for path, want in saved.items():
        got = fresh[path]
        if isinstance(want, bool) or not isinstance(want, (int, float)):
            assert got == want, path
        else:
            assert same_number(float(got), float(want)), f"{path}: {got} != {want}"
