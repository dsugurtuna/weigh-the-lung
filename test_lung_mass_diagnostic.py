"""Pytest suite for lung_mass_diagnostic.py covering synthetic ground-truth scenarios."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import lung_mass_diagnostic as lmd


def _make_pure_breath_df(n_pts: int = 200, seed: int = 42, with_fvc: bool = False, with_arm: bool = False) -> pd.DataFrame:
    """Synthetic cohort where true fibrosis volume V_fib and lung tissue mass M are constant;
    only breath-hold volume V fluctuates (+/- 15% SD), driving pure denominator artifacts."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_pts):
        m_true = rng.uniform(750.0, 1050.0)
        f0_true = rng.uniform(15.0, 30.0)
        v1 = rng.uniform(4500.0, 6500.0)
        vfib = (f0_true / 100.0) * v1
        dlog_v = rng.normal(0.0, 0.14)
        v2 = v1 * np.exp(dlog_v)
        # Small realistic mass noise (1.5%)
        m1 = m_true
        m2 = m_true * np.exp(rng.normal(0.0, 0.015))
        hu1 = (m1 / v1) * 1000.0 - 1000.0
        hu2 = (m2 / v2) * 1000.0 - 1000.0
        f1 = 100.0 * vfib / v1
        f2 = 100.0 * vfib / v2
        arm = "treatment" if (i % 2 == 0) else "placebo"
        # Tiny true treatment slowing on visit 2 if with_arm
        if with_arm and arm == "placebo":
            f2 += 1.0
        # Effort-coupled FVC (tracks breath volume)
        fvc1 = 0.65 * v1 + rng.normal(0, 60.0)
        fvc2 = 0.65 * v2 + rng.normal(0, 60.0)

        for visit, d, f, v, hu, fvc in [(1, "2024-01-10", f1, v1, hu1, fvc1), (2, "2024-07-10", f2, v2, hu2, fvc2)]:
            rec = {
                "patient_id": f"P{i:04d}",
                "visit_date": d,
                "fibrosis_pct": f,
                "lung_vol_ml": v,
                "mean_hu": hu,
            }
            if with_fvc:
                rec["fvc_ml"] = fvc
            if with_arm:
                rec["arm"] = arm
            rows.append(rec)
    return pd.DataFrame(rows)


def _make_zero_breath_effect_df(n_pts: int = 200, seed: int = 7) -> pd.DataFrame:
    """Synthetic cohort where fibrosis_pct is invariant to breath volume (i.e. numerator expands
    proportionally with lung volume) and only carries independent measurement noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_pts):
        m_true = rng.uniform(750.0, 1050.0)
        v1 = rng.uniform(4500.0, 6500.0)
        v2 = v1 * np.exp(rng.normal(0.0, 0.14))
        hu1 = (m_true / v1) * 1000.0 - 1000.0
        hu2 = (m_true / v2) * 1000.0 - 1000.0
        f1 = rng.uniform(15.0, 30.0)
        f2 = f1 + rng.normal(0.0, 0.8)  # independent of v2/v1
        for d, f, v, hu in [("2024-01-10", f1, v1, hu1), ("2024-07-10", f2, v2, hu2)]:
            rows.append({"patient_id": f"Z{i:04d}", "visit_date": d, "fibrosis_pct": f, "lung_vol_ml": v, "mean_hu": hu})
    return pd.DataFrame(rows)


def _make_toshiba_drift_df(n_pts: int = 120, seed: int = 99, include_trachea: bool = True, include_aorta: bool = True) -> pd.DataFrame:
    """Pure breath artifact dataset with severe Toshiba air-HU DC drift (+/- 30 HU) and gain drift."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_pts):
        m_true = rng.uniform(800.0, 1000.0)
        f0 = rng.uniform(18.0, 26.0)
        v1 = rng.uniform(4800.0, 6000.0)
        v2 = v1 * np.exp(rng.normal(0.0, 0.10))
        vfib = (f0 / 100.0) * v1
        true_hu1 = (m_true / v1) * 1000.0 - 1000.0
        true_hu2 = (m_true / v2) * 1000.0 - 1000.0
        f1 = 100.0 * vfib / v1
        f2 = 100.0 * vfib / v2
        # Air-HU offset + slight gain error on Toshiba
        off1, off2 = rng.normal(-15.0, 28.0), rng.normal(-15.0, 28.0)
        g1, g2 = rng.normal(1.0, 0.02), rng.normal(1.0, 0.02)
        for d, f, v, thu, off, g in [("2024-01-01", f1, v1, true_hu1, off1, g1), ("2025-01-01", f2, v2, true_hu2, off2, g2)]:
            hu_obs = -1000.0 + off + g * (thu + 1000.0)
            rec = {
                "patient_id": f"T{i:04d}",
                "visit_date": d,
                "fibrosis_pct": f,
                "lung_vol_ml": v,
                "mean_hu": hu_obs,
                "mfr": "TOSHIBA",
                "kernel": "FC51",
            }
            if include_trachea:
                rec["trachea_median_hu"] = -1000.0 + off
                rec["trachea_p10_hu"] = -1070.0 + off
            if include_aorta:
                rec["aorta_median_hu"] = -1000.0 + off + g * 1040.0
            rows.append(rec)
    return pd.DataFrame(rows)


def test_pure_breath_artifact_recommends_mass_normalization():
    df = _make_pure_breath_df(n_pts=250, seed=42)
    res = lmd.run_mass_diagnostic(df)
    assert res["status"] == "USE_MASS_NORMALIZATION", res
    mean_f0 = res["regression"]["mean_baseline_fibrosis_pct"]
    slope = res["regression"]["dfib_vs_dlogv_before"]["slope"]
    assert abs(slope - (-mean_f0)) < 1.5, f"Expected slope ~ {-mean_f0:.2f}, got {slope:.2f}"
    assert 0.90 <= res["regression"]["normalized_slope_exact_individual_f0"]["slope"] <= 1.10
    assert res["rsd_reduction_pct"] > 70.0
    assert res["deltas_after_per_g_pct"]["pct_move_ge_thresh"] < 5.0


def test_zero_breath_effect_reports_no_volume_artifact():
    df = _make_zero_breath_effect_df(n_pts=250, seed=7)
    res = lmd.run_mass_diagnostic(df)
    assert res["status"] == "NO_VOLUME_ARTIFACT", res
    slope = res["regression"]["dfib_vs_dlogv_before"]["slope"]
    assert abs(slope) < 2.0, f"Expected slope ~ 0, got {slope:.2f}"
    assert res["rsd_reduction_pct"] < 0.0  # normalizing adds breath-volume noise here


def test_toshiba_drift_triggers_warning_and_autocorrects_2pt():
    df = _make_toshiba_drift_df(n_pts=150, include_trachea=True, include_aorta=True)
    # Without calibration: CALIBRATE_HU_FIRST
    res_none = lmd.run_mass_diagnostic(df, calibrate="none")
    assert res_none["status"] == "CALIBRATE_HU_FIRST", res_none
    assert res_none["qc"]["air_drift_detected"] is True
    assert any("AIR_DRIFT_WARN" in w for w in res_none["warnings"])
    assert res_none["volume_mass_diagnostics"]["dmass_raw_rsd_pct"] > 15.0

    # With auto calibration: recovers exact 2-point air+blood mass & recommends mass normalization
    res_auto = lmd.run_mass_diagnostic(df, calibrate="auto")
    assert res_auto["qc"]["calibration_used"] == "airblood2_conditional_auto"
    assert res_auto["qc"]["n_pairs_calibrated"] == 150
    assert res_auto["volume_mass_diagnostics"]["dmass_eff_rsd_pct"] < 0.5
    assert res_auto["status"] == "USE_MASS_NORMALIZATION", res_auto


def test_toshiba_missing_trachea_requires_calibration_first():
    df = _make_toshiba_drift_df(n_pts=80, include_trachea=False, include_aorta=False)
    res = lmd.run_mass_diagnostic(df, calibrate="auto")
    assert res["status"] == "CALIBRATE_HU_FIRST", res
    assert res["qc"]["n_pairs_calibrated"] == 0
    assert any("TOSHIBA" in w.upper() or "AIR_DRIFT_WARN" in w for w in res["warnings"])


def test_fvc_coupling_drops_and_arm_sample_size_savings():
    df = _make_pure_breath_df(n_pts=200, seed=123, with_fvc=True, with_arm=True)
    res = lmd.run_mass_diagnostic(df)
    assert res["fvc_coupling"]["available"] is True
    # Raw ΔFibrosis tracks ΔFVC strongly negatively (bigger breath -> higher FVC, lower fibrosis %)
    assert res["fvc_coupling"]["corr_dfib_dfvc_before"] < -0.75
    assert abs(res["fvc_coupling"]["corr_dfib_dfvc_after"]) < 0.25
    assert res["fvc_coupling"]["delta_abs_r"] < -0.50

    assert res["arm_analysis"]["available"] is True
    assert res["arm_analysis"]["implied_sample_size_ratio"] < 0.10
    assert res["arm_analysis"]["implied_sample_size_savings_pct"] > 90.0


def test_missing_optional_cols_and_cli(tmp_path: Path):
    df = _make_pure_breath_df(n_pts=100, seed=11)
    assert set(df.columns) == set(lmd.REQUIRED_COLS)
    csv_path = tmp_path / "minimal.csv"
    out_json = tmp_path / "out.json"
    df.to_csv(csv_path, index=False)

    proc = subprocess.run(
        [sys.executable, str(ROOT / "lung_mass_diagnostic.py"), "--input", str(csv_path), "--output-json", str(out_json)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LUNG MASS DIAGNOSTIC STATUS: USE_MASS_NORMALIZATION" in proc.stdout
    data = json.loads(out_json.read_text())
    assert data["optional_cols_present"] == []
    assert data["fvc_coupling"]["available"] is False
    assert data["arm_analysis"]["available"] is False


def test_missing_required_col_raises():
    df = pd.DataFrame({"patient_id": ["P1"], "visit_date": ["2024-01-01"], "fibrosis_pct": [20.0]})
    with pytest.raises(ValueError, match="Missing required columns"):
        lmd.run_mass_diagnostic(df)
