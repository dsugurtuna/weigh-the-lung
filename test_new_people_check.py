"""Recompute the harder AI model check and compare it with the README and the report.

The check asks whether a new probe, on 60 new people, can still read the breath
from CT-FM's numbers once the add-on is in place. No downloads are needed.
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent
CHECK = REPO / "ctfm_ml" / "new_people_check"


@pytest.fixture(scope="module")
def results() -> dict:
    spec = importlib.util.spec_from_file_location("recompute", CHECK / "recompute.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute()


def read_rows(name: str) -> list[dict]:
    with open(CHECK / name, newline="") as handle:
        return list(csv.DictReader(handle))


def test_tables_hold_the_right_people_and_no_ids():
    breath = read_rows("breath_60_people.csv")
    scarring = read_rows("scarring_100_people.csv")
    assert len(breath) == 60
    assert len(scarring) == 100
    assert sum(row["scarring_flag"] == "1" for row in scarring) == 50

    for row in breath + scarring:
        for column, value in row.items():
            assert "id" not in column.lower().split("_")
            float(value)  # every cell is a plain number


def test_the_breath_is_still_there(results):
    plain = results["new_probe"]["plain"]["value"]
    addon = results["new_probe"]["addon"]["value"]
    # The pass mark was: at most half of the plain model's r, and below 0.25.
    assert addon > plain / 2
    assert addon > 0.25
    # The range around the add-on's r stays clear of zero too.
    assert results["new_probe"]["addon"]["low"] > 0.25


def test_readme_and_report_show_these_numbers(results):
    readme = " ".join((REPO / "README.md").read_text().split())
    report = " ".join((REPO / "docs" / "TECHNICAL_REPORT.md").read_text().split())
    probe, scar, both = results["new_probe"], results["one_scan"], results["both_scans"]

    assert f"from {probe['plain']['value']:.2f} to {probe['addon']['value']:.2f}" in readme
    assert f"from {scar['plain']['value']:.3f} to {scar['addon']['value']:.3f}" in readme

    def with_range(part: dict, sign: str = "") -> str:
        return f"{part['low']:{sign}.3f} to {part['high']:{sign}.3f}"

    assert f"r = +{probe['addon']['value']:.3f} (95% range {with_range(probe['addon'])})" in report
    assert f"+{probe['plain']['value']:.3f} ({with_range(probe['plain'])})" in report
    assert f"{probe['change']['value']:.3f} ({with_range(probe['change'], '+')})" in report
    assert f"from {scar['plain']['value']:.3f} to {scar['addon']['value']:.3f}" in report
    assert f"with a 95% range of {with_range(scar['change'], '+')}" in report
    assert f"from {both['plain']['value']:.3f} to {both['addon']['value']:.3f}" in report
