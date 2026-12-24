#!/usr/bin/env python3
"""
First CT-FM breath check: embedding-space adapter training & evaluation on frozen 3D CT-FM
embeddings (512-d final-stage pooled SegResEncoder output).

Read this first: the breath probe in this script learns from train_bo, the same 70 pairs that train
M1, M3 and M4. A low probe r here does not prove that the breath is gone. new_people_check/ tests M3
with a new probe on new people, and there the breath can still be read.

Strictly disjoint PatientID splits enforced programmatically:
  - train_bo (n=70): real NLST breath-only pairs (|dV|>10%, |dM|<3%) + 2 synthetic
                     mass-preserving warps per scan 1 (140 warp pairs)
  - val_bo   (n=15): breath-only hyperparameter / checkpoint selection only
                     (never touches downstream disease labels)
  - test_bo  (n=15): held-out breath-only pairs
  - test_bflag (n=20): held-out radiologist-flagged breath_one_only == True pairs
  - eval_fib_pos (n=40) + eval_neg (n=40) = 80 held-out disease-eval patients

Models compared (3 random seeds [0, 1, 2] for neural adapters):
  - M0a_frozen_raw : Frozen CT-FM raw 512-d embedding
  - M0b_frozen_std : Frozen CT-FM train_bo-standardized 512-d embedding (primary baseline)
  - M1_naive_align : Residual MLP minimizing pair MSE + cosine ONLY (no anchor/VICReg -> collapse control)
  - M2_synth_warp  : Residual MLP trained ONLY on 140 synthetic mass-preserving warps + anchor + VICReg
  - M3_mass_mined  : Residual MLP trained ONLY on 70 real mass-mined breath-only pairs + anchor + VICReg
  - M4a_lin_axis1  : Closed-form rank-1 mean breath-axis erasure (LEACE-style, zero hparams)
  - M4b_lin_pca    : Closed-form top-k breath-difference PCA null-space projection (k chosen on val_bo)
"""

from __future__ import annotations

import itertools
import json
import math
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

WORK_DIR = Path(__file__).resolve().parent
DATA_DIR = WORK_DIR / "data"
RESULTS_PATH = WORK_DIR / "ml_results.json"

SEEDS = [0, 1, 2]
N_BOOT = 1000


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class ResidualAdapter(nn.Module):
    """Disciplined 2-layer bottleneck residual MLP for n=70 pairs."""

    def __init__(self, dim: int = 512, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        # Initialize residual branch near zero so training starts at frozen CT-FM
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


def vicreg_var_loss(z: torch.Tensor, target_std: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return torch.mean(F.relu(target_std - std))


def vicreg_cov_loss(z: torch.Tensor) -> torch.Tensor:
    n, d = z.shape
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(n - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return (off ** 2).sum() / d


def train_naive_adapter(x1_tr: np.ndarray, x2_tr: np.ndarray, seed: int, epochs: int = 300, lr: float = 1e-3) -> ResidualAdapter:
    """Model 1: Naive alignment control (NO anchor, NO variance/covariance regularization)."""
    set_seed(seed)
    model = ResidualAdapter(dim=x1_tr.shape[1], hidden=128, dropout=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    t1 = torch.from_numpy(x1_tr).float()
    t2 = torch.from_numpy(x2_tr).float()
    model.train()
    for _ in range(epochs):
        z1 = model(t1)
        z2 = model(t2)
        mse = F.mse_loss(z1, z2)
        cos = (1.0 - F.cosine_similarity(z1, z2, dim=-1)).mean()
        loss = mse + cos
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


def train_reg_adapter(
    x1_tr: np.ndarray,
    x2_tr: np.ndarray,
    lam_inv: float,
    lam_anc: float,
    lam_var: float,
    lam_cov: float,
    seed: int,
    epochs: int = 300,
    lr: float = 1e-3,
    wd: float = 1e-3,
) -> ResidualAdapter:
    """Models 2 & 3: Residual MLP with alignment + anchor + VICReg variance & covariance."""
    set_seed(seed)
    model = ResidualAdapter(dim=x1_tr.shape[1], hidden=128, dropout=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    t1 = torch.from_numpy(x1_tr).float()
    t2 = torch.from_numpy(x2_tr).float()
    model.train()
    for _ in range(epochs):
        z1 = model(t1)
        z2 = model(t2)
        z_all = torch.cat([z1, z2], dim=0)
        loss_inv = F.mse_loss(z1, z2)
        loss_anc = 0.5 * (F.mse_loss(z1, t1) + F.mse_loss(z2, t2))
        loss_var = vicreg_var_loss(z_all, target_std=1.0)
        loss_cov = vicreg_cov_loss(z_all)
        loss = lam_inv * loss_inv + lam_anc * loss_anc + lam_var * loss_var + lam_cov * loss_cov
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def apply_adapter(model: ResidualAdapter, x: np.ndarray) -> np.ndarray:
    return model(torch.from_numpy(x).float()).numpy().astype(np.float32)


def pairwise_l2_inter(z: np.ndarray) -> np.ndarray:
    """All upper-triangular pairwise L2 distances."""
    diffs = z[:, None, :] - z[None, :, :]
    dmat = np.sqrt(np.maximum((diffs ** 2).sum(axis=-1), 0.0))
    iu = np.triu_indices(len(z), k=1)
    return dmat[iu]


def pairwise_cos_dist_inter(z: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    zn = z / norms
    sim = np.clip(zn @ zn.T, -1.0, 1.0)
    dmat = 1.0 - sim
    iu = np.triu_indices(len(z), k=1)
    return dmat[iu]


def norm_drift_metrics(z1: np.ndarray, z2: np.ndarray, z_gallery: np.ndarray | None = None) -> dict:
    """Normalized intra-patient breath drift divided by mean inter-patient distance."""
    g = z1 if z_gallery is None else z_gallery
    intra_l2 = np.linalg.norm(z2 - z1, axis=1)
    inter_l2 = pairwise_l2_inter(g)
    inter_l2_mean = float(np.mean(inter_l2))

    n1 = np.maximum(np.linalg.norm(z1, axis=1, keepdims=True), 1e-12)
    n2 = np.maximum(np.linalg.norm(z2, axis=1, keepdims=True), 1e-12)
    intra_cos = 1.0 - np.clip(np.sum((z1 / n1) * (z2 / n2), axis=1), -1.0, 1.0)
    inter_cos = pairwise_cos_dist_inter(g)
    inter_cos_mean = float(np.mean(inter_cos))

    return {
        "intra_l2_mean": float(np.mean(intra_l2)),
        "inter_l2_mean": inter_l2_mean,
        "norm_l2_drift": float(np.mean(intra_l2) / max(inter_l2_mean, 1e-12)),
        "intra_cos_mean": float(np.mean(intra_cos)),
        "inter_cos_mean": inter_cos_mean,
        "norm_cos_drift": float(np.mean(intra_cos) / max(inter_cos_mean, 1e-12)),
        "per_pair_norm_l2": intra_l2 / max(inter_l2_mean, 1e-12),
        "per_pair_norm_cos": intra_cos / max(inter_cos_mean, 1e-12),
    }


def effective_rank(z: np.ndarray) -> float:
    zc = z - z.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(zc, compute_uv=False)
    sv = sv[sv > 1e-12]
    if len(sv) == 0:
        return 0.0
    p = sv / sv.sum()
    return float(np.exp(-np.sum(p * np.log(p + 1e-15))))


def retrieval_metrics(z1_gallery: np.ndarray, z2_query: np.ndarray) -> dict:
    """Cosine nearest-neighbor patient self-retrieval (scan2 -> matching scan1)."""
    ng = np.maximum(np.linalg.norm(z1_gallery, axis=1, keepdims=True), 1e-12)
    nq = np.maximum(np.linalg.norm(z2_query, axis=1, keepdims=True), 1e-12)
    sim = (z2_query / nq) @ (z1_gallery / ng).T  # (n, n)
    order = np.argsort(-sim, axis=1)
    ranks = np.array([int(np.where(order[i] == i)[0][0]) + 1 for i in range(len(z2_query))])
    return {
        "top1": float(np.mean(ranks == 1)),
        "top5": float(np.mean(ranks <= 5)),
        "mrr": float(np.mean(1.0 / ranks)),
    }


def geometry_stats(z: np.ndarray, x_ref: np.ndarray | None = None) -> dict:
    std_z = z.std(axis=0)
    out = {
        "effective_rank": effective_rank(z),
        "std_mean": float(std_z.mean()),
        "std_p10": float(np.percentile(std_z, 10)),
        "std_min": float(std_z.min()),
    }
    if x_ref is not None:
        std_r = x_ref.std(axis=0)
        mean_r = max(float(std_r.mean()), 1e-12)
        out["std_mean_ratio"] = float(std_z.mean() / mean_r)
        out["std_min_ratio"] = float(std_z.min() / mean_r)
        out["erank_ratio"] = float(out["effective_rank"] / max(effective_rank(x_ref), 1e-12))
        nz = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        nx = np.maximum(np.linalg.norm(x_ref, axis=1, keepdims=True), 1e-12)
        out["anchor_cos"] = float(np.mean(np.sum((z / nz) * (x_ref / nx), axis=1)))
    return out


def cv_probe_patient(z1: np.ndarray, z2: np.ndarray, y: np.ndarray, C: float = 0.1) -> dict:
    """Strict 5-fold patient-grouped stratified CV logistic regression probe.
    StandardScaler fit strictly inside each training fold.
    Returns AUROC (scan1-only, mean-of-scans, and pooled OOF both-scans) plus
    OOF per-scan probabilities P(y=1 | scan1) and P(y=1 | scan2) for stability analysis.
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_p1_only = np.zeros(len(y), dtype=np.float64)
    oof_p_mean = np.zeros(len(y), dtype=np.float64)
    oof_p1_both = np.zeros(len(y), dtype=np.float64)
    oof_p2_both = np.zeros(len(y), dtype=np.float64)

    for tr, te in skf.split(z1, y):
        # 1) Scan-1 only probe
        sc = StandardScaler().fit(z1[tr])
        clf = LogisticRegression(C=C, max_iter=2000)
        clf.fit(sc.transform(z1[tr]), y[tr])
        oof_p1_only[te] = clf.predict_proba(sc.transform(z1[te]))[:, 1]

        # 2) Mean-of-scans probe
        zm = 0.5 * (z1 + z2)
        sc_m = StandardScaler().fit(zm[tr])
        clf_m = LogisticRegression(C=C, max_iter=2000)
        clf_m.fit(sc_m.transform(zm[tr]), y[tr])
        oof_p_mean[te] = clf_m.predict_proba(sc_m.transform(zm[te]))[:, 1]

        # 3) Dual-scan probe: fit on both scans of train-fold patients only, then predict scan 1 and scan 2 separately on the test fold
        X_tr_b = np.vstack([z1[tr], z2[tr]])
        y_tr_b = np.concatenate([y[tr], y[tr]])
        sc_b = StandardScaler().fit(X_tr_b)
        clf_b = LogisticRegression(C=C, max_iter=2000)
        clf_b.fit(sc_b.transform(X_tr_b), y_tr_b)
        oof_p1_both[te] = clf_b.predict_proba(sc_b.transform(z1[te]))[:, 1]
        oof_p2_both[te] = clf_b.predict_proba(sc_b.transform(z2[te]))[:, 1]

    return {
        "auroc_scan1": float(roc_auc_score(y, oof_p1_only)),
        "auroc_mean": float(roc_auc_score(y, oof_p_mean)),
        "auroc_oof_s1": float(roc_auc_score(y, oof_p1_both)),
        "auroc_oof_s2": float(roc_auc_score(y, oof_p2_both)),
        "oof_p1_only": oof_p1_only,
        "oof_p_mean": oof_p_mean,
        "oof_p1_both": oof_p1_both,
        "oof_p2_both": oof_p2_both,
    }


def breath_axis_erasure_metrics(
    z1_all: np.ndarray,
    z2_all: np.ndarray,
    dvol_all: np.ndarray,
    dhu_all: np.ndarray,
    idx_train: np.ndarray,
    idx_test35: np.ndarray,
    idx_eval_hi: np.ndarray,
    u_ref_frozen: np.ndarray,
) -> dict:
    """Measure how well the physical breath signal (dvol_pct / dHU) can be read from
    representation z, via:
      1) Out-of-sample Ridge probe trained on train_bo (z2-z1 -> dvol_pct), applied
         to held-out test_all35 and eval_hi (Pearson r and R^2). A low |r| only says
         that this probe cannot read the breath swing. The probe learns from the pairs
         that trained M1, M3 and M4, so a new probe may still read it.
      2) Remaining projection energy along the frozen train breath axis u_ref_frozen
         (for same-space models) and correlation of delta(z · u_ref_frozen) with dvol_pct.
    """
    dz_tr = z2_all[idx_train] - z1_all[idx_train]
    dz_te = z2_all[idx_test35] - z1_all[idx_test35]
    dz_eh = z2_all[idx_eval_hi] - z1_all[idx_eval_hi]
    y_tr = dvol_all[idx_train]
    y_te = dvol_all[idx_test35]
    y_eh = dvol_all[idx_eval_hi]

    reg = Ridge(alpha=500.0).fit(dz_tr, y_tr)
    p_te = reg.predict(dz_te)
    p_eh = reg.predict(dz_eh)
    r_te = float(np.corrcoef(p_te, y_te)[0, 1]) if np.std(p_te) > 1e-8 else 0.0
    r_eh = float(np.corrcoef(p_eh, y_eh)[0, 1]) if np.std(p_eh) > 1e-8 else 0.0
    r2_te = float(1.0 - np.sum((y_te - p_te) ** 2) / max(np.sum((y_te - y_te.mean()) ** 2), 1e-12))

    # Also correlation along frozen u_ref_frozen (and energy fraction)
    proj_te = dz_te @ u_ref_frozen
    r_u_vol = float(np.corrcoef(proj_te, y_te)[0, 1]) if np.std(proj_te) > 1e-8 else 0.0
    r_u_hu = float(np.corrcoef(proj_te, dhu_all[idx_test35])[0, 1]) if np.std(proj_te) > 1e-8 else 0.0
    e_frac_te = float(np.mean(proj_te ** 2) / max(np.mean(np.sum(dz_te ** 2, axis=1)), 1e-12))

    # The Ridge is fit on train_bo only and scored on test_all35. It is never re-fit on the test pairs.
    return {
        "dvol_ridge_r_t35": r_te,
        "dvol_ridge_r2_t35": r2_te,
        "dvol_ridge_r_evhi": r_eh,
        "u_ref_r_dvol_t35": r_u_vol,
        "u_ref_r_dhu_t35": r_u_hu,
        "u_ref_energy_frac_t35": e_frac_te,
    }


def evaluate_transform(
    name: str,
    z1_all: np.ndarray,
    z2_all: np.ndarray,
    x1_ref_all: np.ndarray,
    splits: dict[str, np.ndarray],
    eval_meta: pd.DataFrame,
    manifest_dvol: np.ndarray | None = None,
    manifest_dhu: np.ndarray | None = None,
    u_ref_frozen: np.ndarray | None = None,
) -> tuple[dict, dict]:
    """Compute every leak-free evaluation metric for one transformed embedding space."""
    idx_val = splits["val_bo"]
    idx_tbo = splits["test_bo"]
    idx_tbf = splits["test_bflag"]
    idx_t35 = splits["test_all35"]
    idx_eval = splits["eval_all80"]
    idx_eval_hi = splits["eval_hi"]
    idx_eval_lo = splits["eval_lo"]

    # Combined held-out breath-test gallery (n=35 scan 1) for consistent inter-patient denominator
    gal_35 = z1_all[idx_t35]
    gal_80 = z1_all[idx_eval]

    d_val = norm_drift_metrics(z1_all[idx_val], z2_all[idx_val])
    d_tbo = norm_drift_metrics(z1_all[idx_tbo], z2_all[idx_tbo], z_gallery=gal_35)
    d_tbf = norm_drift_metrics(z1_all[idx_tbf], z2_all[idx_tbf], z_gallery=gal_35)
    d_t35 = norm_drift_metrics(z1_all[idx_t35], z2_all[idx_t35], z_gallery=gal_35)
    d_ev_hi = norm_drift_metrics(z1_all[idx_eval_hi], z2_all[idx_eval_hi], z_gallery=gal_80)
    d_ev_lo = norm_drift_metrics(z1_all[idx_eval_lo], z2_all[idx_eval_lo], z_gallery=gal_80)

    # Anti-collapse geometry & retrieval
    geom_35 = geometry_stats(z1_all[idx_t35], x1_ref_all[idx_t35])
    geom_80 = geometry_stats(z1_all[idx_eval], x1_ref_all[idx_eval])
    reid_35 = retrieval_metrics(z1_all[idx_t35], z2_all[idx_t35])

    # Downstream disease probes, on the held-out n=80 only
    y_fib = eval_meta["fibrosis61_both"].astype(int).to_numpy()
    y_emp_any = eval_meta["emphysema59_any"].astype(int).to_numpy()
    y_emp_both = eval_meta["emphysema59_both"].astype(int).to_numpy()
    hi_mask = (eval_meta["dvol_pct"].abs() > 10.0).to_numpy()
    lo_mask = (eval_meta["dvol_pct"].abs() < 5.0).to_numpy()

    fib_p = cv_probe_patient(z1_all[idx_eval], z2_all[idx_eval], y_fib, C=0.1)
    fib_c001 = cv_probe_patient(z1_all[idx_eval], z2_all[idx_eval], y_fib, C=0.01)
    fib_c1 = cv_probe_patient(z1_all[idx_eval], z2_all[idx_eval], y_fib, C=1.0)
    emp_any_p = cv_probe_patient(z1_all[idx_eval], z2_all[idx_eval], y_emp_any, C=0.1)
    emp_both_p = cv_probe_patient(z1_all[idx_eval], z2_all[idx_eval], y_emp_both, C=0.1)

    dp_fib = np.abs(fib_p["oof_p2_both"] - fib_p["oof_p1_both"])
    flip_fib = ((fib_p["oof_p1_both"] >= 0.5) != (fib_p["oof_p2_both"] >= 0.5)).astype(float)

    metrics = {
        "name": name,
        "val_norm_l2": d_val["norm_l2_drift"],
        "val_norm_cos": d_val["norm_cos_drift"],
        "test_bo_norm_l2": d_tbo["norm_l2_drift"],
        "test_bo_norm_cos": d_tbo["norm_cos_drift"],
        "test_bflag_norm_l2": d_tbf["norm_l2_drift"],
        "test_bflag_norm_cos": d_tbf["norm_cos_drift"],
        "test_all35_norm_l2": d_t35["norm_l2_drift"],
        "test_all35_norm_cos": d_t35["norm_cos_drift"],
        "eval_hi_norm_l2": d_ev_hi["norm_l2_drift"],
        "eval_hi_norm_cos": d_ev_hi["norm_cos_drift"],
        "eval_lo_norm_l2": d_ev_lo["norm_l2_drift"],
        "eval_lo_norm_cos": d_ev_lo["norm_cos_drift"],
        "reid_top1_35": reid_35["top1"],
        "reid_top5_35": reid_35["top5"],
        "reid_mrr_35": reid_35["mrr"],
        "erank_35": geom_35["effective_rank"],
        "erank_80": geom_80["effective_rank"],
        "erank_ratio_80": geom_80.get("erank_ratio", 1.0),
        "std_mean_ratio_80": geom_80.get("std_mean_ratio", 1.0),
        "std_min_ratio_80": geom_80.get("std_min_ratio", 1.0),
        "anchor_cos_80": geom_80.get("anchor_cos", 1.0),
        "fib_auroc_scan1": fib_p["auroc_scan1"],
        "fib_auroc_mean": fib_p["auroc_mean"],
        "fib_auroc_oof_s1": fib_p["auroc_oof_s1"],
        "fib_auroc_oof_s2": fib_p["auroc_oof_s2"],
        "fib_auroc_mean_C001": fib_c001["auroc_mean"],
        "fib_auroc_mean_C1": fib_c1["auroc_mean"],
        "emp_any_auroc_scan1": emp_any_p["auroc_scan1"],
        "emp_any_auroc_mean": emp_any_p["auroc_mean"],
        "emp_both_auroc_scan1": emp_both_p["auroc_scan1"],
        "emp_both_auroc_mean": emp_both_p["auroc_mean"],
        "fib_dp_hi_mean": float(dp_fib[hi_mask].mean()),
        "fib_flip_hi": float(flip_fib[hi_mask].mean()),
        "fib_flip_hi_pos": float(flip_fib[hi_mask & (y_fib == 1)].mean()),
        "fib_flip_hi_neg": float(flip_fib[hi_mask & (y_fib == 0)].mean()),
        "fib_dp_lo_mean": float(dp_fib[lo_mask].mean()),
        "fib_flip_lo": float(flip_fib[lo_mask].mean()),
    }
    if manifest_dvol is not None and manifest_dhu is not None and u_ref_frozen is not None:
        metrics.update(
            breath_axis_erasure_metrics(
                z1_all, z2_all, manifest_dvol, manifest_dhu,
                splits["train_bo"], splits["test_all35"], splits["eval_hi"], u_ref_frozen,
            )
        )
    raw_arrays = {
        "z1_eval": z1_all[idx_eval],
        "z2_eval": z2_all[idx_eval],
        "z1_t35": z1_all[idx_t35],
        "z2_t35": z2_all[idx_t35],
        "z1_tbo": z1_all[idx_tbo],
        "z2_tbo": z2_all[idx_tbo],
        "z1_tbf": z1_all[idx_tbf],
        "z2_tbf": z2_all[idx_tbf],
        "oof_fib_mean": fib_p["oof_p_mean"],
        "oof_fib_s1": fib_p["oof_p1_only"],
        "oof_fib_p1_both": fib_p["oof_p1_both"],
        "oof_fib_p2_both": fib_p["oof_p2_both"],
        "oof_emp_any_mean": emp_any_p["oof_p_mean"],
        "dp_fib_hi": dp_fib[hi_mask],
    }
    return metrics, raw_arrays


def bootstrap_auroc_ci(y: np.ndarray, p: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_bootstrap_delta_drift(z1_a, z2_a, z1_b, z2_b, gal_a=None, gal_b=None, n_boot: int = N_BOOT, seed: int = 1) -> dict:
    """Paired patient bootstrap comparing norm drift (model A - model B)."""
    rng = np.random.default_rng(seed)
    n = len(z1_a)
    ga = z1_a if gal_a is None else gal_a
    gb = z1_b if gal_b is None else gal_b
    ng = len(ga)
    d_l2, d_cos = [], []
    # Precompute pair intra distances
    in_l2_a = np.linalg.norm(z2_a - z1_a, axis=1)
    in_l2_b = np.linalg.norm(z2_b - z1_b, axis=1)
    def cos_pair(u, v):
        un = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
        vn = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        return 1.0 - np.clip(np.sum(un * vn, axis=1), -1.0, 1.0)
    in_c_a = cos_pair(z1_a, z2_a)
    in_c_b = cos_pair(z1_b, z2_b)

    # Precompute gallery distance matrices
    def l2_mat(x):
        diff = x[:, None, :] - x[None, :, :]
        return np.sqrt(np.maximum((diff ** 2).sum(axis=-1), 0.0))
    def cos_mat(x):
        xn = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        return 1.0 - np.clip(xn @ xn.T, -1.0, 1.0)
    ml2_a, ml2_b = l2_mat(ga), l2_mat(gb)
    mc_a, mc_b = cos_mat(ga), cos_mat(gb)
    same_gal = (gal_a is None)

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        gidx = idx if same_gal else rng.integers(0, ng, size=ng)
        iu = np.triu_indices(len(gidx), k=1)
        ra_l2 = in_l2_a[idx].mean() / max(ml2_a[np.ix_(gidx, gidx)][iu].mean(), 1e-12)
        rb_l2 = in_l2_b[idx].mean() / max(ml2_b[np.ix_(gidx, gidx)][iu].mean(), 1e-12)
        ra_c = in_c_a[idx].mean() / max(mc_a[np.ix_(gidx, gidx)][iu].mean(), 1e-12)
        rb_c = in_c_b[idx].mean() / max(mc_b[np.ix_(gidx, gidx)][iu].mean(), 1e-12)
        d_l2.append(ra_l2 - rb_l2)
        d_cos.append(ra_c - rb_c)
    d_l2 = np.array(d_l2)
    d_cos = np.array(d_cos)
    def summ(arr):
        p = 2.0 * min(float(np.mean(arr <= 0)), float(np.mean(arr >= 0)))
        return {"mean_delta": float(arr.mean()), "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))], "p_two_sided": float(min(p, 1.0))}
    return {"norm_l2": summ(d_l2), "norm_cos": summ(d_cos)}


def paired_bootstrap_delta_auroc(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = N_BOOT, seed: int = 2) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    diffs = np.array(diffs)
    p = 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    return {
        "delta": float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_two_sided": float(min(p, 1.0)),
    }


def paired_bootstrap_delta_mean(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    d = a - b
    n = len(d)
    boots = np.array([d[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    p = 2.0 * min(float(np.mean(boots <= 0)), float(np.mean(boots >= 0)))
    return {
        "delta": float(d.mean()),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "p_two_sided": float(min(p, 1.0)),
    }


def pca_projection(x: np.ndarray, Vk: np.ndarray) -> np.ndarray:
    return (x - (x @ Vk.T) @ Vk).astype(np.float32)


def main() -> None:
    manifest = pd.read_parquet(DATA_DIR / "manifest.parquet")
    data = np.load(DATA_DIR / "ctfm_embeddings.npz", allow_pickle=True)
    warp_df = pd.read_parquet(DATA_DIR / "warp_manifest.parquet")

    # Check PatientID alignment and that no patient sits in two splits
    pids = data["patient_id"]
    assert np.array_equal(pids, manifest["PatientID"].to_numpy()), "Manifest/npz PatientID mismatch"
    split_arr = manifest["split"].to_numpy()

    splits = {
        "train_bo": np.where(split_arr == "train_bo")[0],
        "val_bo": np.where(split_arr == "val_bo")[0],
        "test_bo": np.where(split_arr == "test_bo")[0],
        "test_bflag": np.where(split_arr == "test_bflag")[0],
        "test_all35": np.where(np.isin(split_arr, ["test_bo", "test_bflag"]))[0],
        "eval_fib_pos": np.where(split_arr == "eval_fib_pos")[0],
        "eval_neg": np.where(split_arr == "eval_neg")[0],
        "eval_all80": np.where(np.isin(split_arr, ["eval_fib_pos", "eval_neg"]))[0],
    }
    eval_meta = manifest.iloc[splits["eval_all80"]].reset_index(drop=True)
    splits["eval_hi"] = splits["eval_all80"][eval_meta["dvol_pct"].abs().to_numpy() > 10.0]
    splits["eval_lo"] = splits["eval_all80"][eval_meta["dvol_pct"].abs().to_numpy() < 5.0]

    # Assert zero PatientID overlap across disjoint splits
    disjoint_keys = ["train_bo", "val_bo", "test_bo", "test_bflag", "eval_fib_pos", "eval_neg"]
    for i in range(len(disjoint_keys)):
        for j in range(i + 1, len(disjoint_keys)):
            a = set(pids[splits[disjoint_keys[i]]])
            b = set(pids[splits[disjoint_keys[j]]])
            assert len(a & b) == 0, f"LEAKAGE: {disjoint_keys[i]} vs {disjoint_keys[j]} overlap={a & b}"
    # Verify warps come only from train_bo patients
    assert set(data["warp_patient_id"]).issubset(set(pids[splits["train_bo"]])), "Leakage: warps outside train_bo"
    print("[Sanity] Zero PatientID overlap verified across all 6 splits & warps.")
    print("[Sanity] Counts:", {k: len(v) for k, v in splits.items()})

    # Raw 512-d embeddings (official CT-FM final-stage GAP output)
    e1_raw = data["emb_s5_1"].astype(np.float32)
    e2_raw = data["emb_s5_2"].astype(np.float32)
    ew_raw = data["warp_s5"].astype(np.float32)
    w_orig_row = data["warp_orig_row"].astype(int)

    # Fit StandardScaler on train_bo only (both scan 1 & scan 2)
    X_tr_fit = np.vstack([e1_raw[splits["train_bo"]], e2_raw[splits["train_bo"]]])
    mu_tr = X_tr_fit.mean(axis=0, keepdims=True)
    sd_tr = np.maximum(X_tr_fit.std(axis=0, keepdims=True), 1e-6)
    def std_fn(x: np.ndarray) -> np.ndarray:
        return ((x - mu_tr) / sd_tr).astype(np.float32)

    e1_std = std_fn(e1_raw)
    e2_std = std_fn(e2_raw)
    ew_std = std_fn(ew_raw)
    x1_tr = e1_std[splits["train_bo"]]
    x2_tr = e2_std[splits["train_bo"]]
    x1_w_orig = e1_std[w_orig_row]
    x2_w_warp = ew_std

    y_fib = eval_meta["fibrosis61_both"].astype(int).to_numpy()
    y_emp_any = eval_meta["emphysema59_any"].astype(int).to_numpy()
    y_emp_both = eval_meta["emphysema59_both"].astype(int).to_numpy()
    manifest_dvol = manifest["dvol_pct"].to_numpy(dtype=np.float64)
    manifest_dhu = manifest["dhu"].to_numpy(dtype=np.float64)

    # Reference signed breath axis of the frozen model, computed from train_bo only
    signs_tr = np.sign(manifest_dvol[splits["train_bo"]])[:, None].astype(np.float32)
    u_ref_frozen = np.mean(signs_tr * (x2_tr - x1_tr), axis=0)
    u_ref_frozen = u_ref_frozen / max(np.linalg.norm(u_ref_frozen), 1e-12)

    def eval_fn(name, z1, z2, xref=e1_std):
        return evaluate_transform(
            name, z1, z2, xref, splits, eval_meta,
            manifest_dvol=manifest_dvol, manifest_dhu=manifest_dhu, u_ref_frozen=u_ref_frozen,
        )

    print(f"[Eval Labels] n={len(eval_meta)}, fib_both={y_fib.sum()}, emp_any={y_emp_any.sum()}, emp_both={y_emp_both.sum()}, "
          f"|dV|>10={len(splits['eval_hi'])}, |dV|<5={len(splits['eval_lo'])}")

    results_per_model: dict[str, dict] = {}
    saved_raw: dict[str, dict] = {}

    # --- Model 0a: Frozen CT-FM (raw) ---
    m0a, r0a = eval_fn("M0a_frozen_raw", e1_raw, e2_raw, e1_raw)
    results_per_model["M0a_frozen_raw"] = {"mean": m0a, "std": {}, "seeds": [m0a]}
    saved_raw["M0a_frozen_raw"] = r0a

    # --- Model 0b: Frozen CT-FM (train_bo-standardized) ---
    m0b, r0b = eval_fn("M0b_frozen_std", e1_std, e2_std, e1_std)
    results_per_model["M0b_frozen_std"] = {"mean": m0b, "std": {}, "seeds": [m0b]}
    saved_raw["M0b_frozen_std"] = r0b

    # --- Multi-scale diagnostic (s4=256d, concat s4+s5=768d) ---
    s4_1, s4_2 = data["emb_s4_1"].astype(np.float32), data["emb_s4_2"].astype(np.float32)
    s3_1, s3_2 = data["emb_s3_1"].astype(np.float32), data["emb_s3_2"].astype(np.float32)
    ms_diag = {}
    for mname, a1, a2 in [
        ("frozen_s3_128d", s3_1, s3_2),
        ("frozen_s4_256d", s4_1, s4_2),
        ("frozen_s5_512d", e1_raw, e2_raw),
        ("frozen_s4s5_768d", np.hstack([s4_1, e1_raw]), np.hstack([s4_2, e2_raw])),
    ]:
        fit_m = np.vstack([a1[splits["train_bo"]], a2[splits["train_bo"]]])
        mu_m, sd_m = fit_m.mean(0, keepdims=True), np.maximum(fit_m.std(0, keepdims=True), 1e-6)
        mm, _ = evaluate_transform(mname, (a1 - mu_m) / sd_m, (a2 - mu_m) / sd_m, (a1 - mu_m) / sd_m, splits, eval_meta)
        ms_diag[mname] = {
            "test_all35_norm_l2": mm["test_all35_norm_l2"],
            "fib_auroc_mean": mm["fib_auroc_mean"],
            "emp_any_auroc_mean": mm["emp_any_auroc_mean"],
            "fib_dp_hi_mean": mm["fib_dp_hi_mean"],
            "fib_flip_hi": mm["fib_flip_hi"],
            "reid_top1_35": mm["reid_top1_35"],
        }

    # --- Model 4a: Closed-form Rank-1 Mean Signed Breath-Axis Erasure ---
    m4a, r4a = eval_fn("M4a_lin_axis1", pca_projection(e1_std, u_ref_frozen[None, :]), pca_projection(e2_std, u_ref_frozen[None, :]))
    results_per_model["M4a_lin_axis1"] = {"mean": m4a, "std": {}, "seeds": [m4a]}
    saved_raw["M4a_lin_axis1"] = r4a

    # --- Model 4b: Closed-form Top-k Breath-Diff PCA Nullspace Projection ---
    D_tr = x2_tr - x1_tr
    _, s_diff, Vt_diff = np.linalg.svd(D_tr, full_matrices=False)
    pca_curve = []
    best_k = 1
    best_val_l2 = 1e9
    for k in [1, 2, 4, 8, 16, 32]:
        Vk = Vt_diff[:k]
        z1_k = pca_projection(e1_std, Vk)
        z2_k = pca_projection(e2_std, Vk)
        mk, rk = eval_fn(f"M4b_lin_pca_k{k}", z1_k, z2_k)
        var_ret = float(np.var(z1_k[splits["val_bo"]]) / np.var(e1_std[splits["val_bo"]]))
        pca_curve.append({"k": k, "var_retention_val": var_ret, "val_norm_l2": mk["val_norm_l2"],
                          "test_all35_norm_l2": mk["test_all35_norm_l2"], "fib_auroc_mean": mk["fib_auroc_mean"],
                          "emp_any_auroc_mean": mk["emp_any_auroc_mean"], "reid_top1_35": mk["reid_top1_35"],
                          "erank_80": mk["erank_80"], "dvol_ridge_r_t35": mk["dvol_ridge_r_t35"]})
        # Select on val_bo only, with no disease labels. Require >= 70% variance retention, since PC1 of the differences is 24.5% of val variance.
        if var_ret >= 0.70 and mk["val_norm_l2"] < best_val_l2:
            best_val_l2 = mk["val_norm_l2"]
            best_k = k
    Vk_best = Vt_diff[:best_k]
    m4b, r4b = eval_fn(f"M4b_lin_pca_k{best_k}", pca_projection(e1_std, Vk_best), pca_projection(e2_std, Vk_best))
    results_per_model["M4b_lin_pca"] = {"selected_k": best_k, "mean": m4b, "std": {}, "seeds": [m4b], "k_curve": pca_curve}
    saved_raw["M4b_lin_pca"] = r4b
    print(f"[M4b] Selected k={best_k} on val_bo (val_norm_l2={best_val_l2:.4f})")

    # --- Model 1: Naive Alignment Control (3 seeds) ---
    m1_seeds, r1_list = [], []
    for sd in SEEDS:
        mdl = train_naive_adapter(x1_tr, x2_tr, seed=sd, epochs=300, lr=1e-3)
        z1_m = apply_adapter(mdl, e1_std)
        z2_m = apply_adapter(mdl, e2_std)
        mm, rr = eval_fn("M1_naive_align", z1_m, z2_m)
        m1_seeds.append(mm)
        r1_list.append(rr)
    results_per_model["M1_naive_align"] = aggregate_seeds(m1_seeds)
    saved_raw["M1_naive_align"] = r1_list[0]

    # --- Hyperparameter grid tuned strictly on val_bo (seed 0) with anti-collapse gates ---
    # lam_cov is kept small. A value of 0.04 over-whitened the 512-d features and failed every gate.
    grid = list(itertools.product([5.0, 10.0], [0.5, 2.0, 5.0], [1.0, 2.5], [0.0, 0.001, 0.005]))
    # (lam_inv, lam_anc, lam_var, lam_cov)

    def tune_on_val(x1_fit: np.ndarray, x2_fit: np.ndarray, label: str) -> tuple[tuple, list[dict]]:
        records = []
        best_cfg = (5.0, 2.0, 2.5, 0.001)
        best_score = 1e9
        for cfg in grid:
            l_inv, l_anc, l_var, l_cov = cfg
            mdl = train_reg_adapter(x1_fit, x2_fit, l_inv, l_anc, l_var, l_cov, seed=0, epochs=300, lr=1e-3)
            zv1 = apply_adapter(mdl, e1_std[splits["val_bo"]])
            zv2 = apply_adapter(mdl, e2_std[splits["val_bo"]])
            dv = norm_drift_metrics(zv1, zv2)["norm_l2_drift"]
            gv = geometry_stats(zv1, e1_std[splits["val_bo"]])
            passes = (
                gv["std_mean_ratio"] >= 0.85
                and gv["erank_ratio"] >= 0.85
                and gv["anchor_cos"] >= 0.80
            )
            records.append({
                "cfg": list(cfg),
                "val_norm_l2": float(dv),
                "val_std_ratio": gv["std_mean_ratio"],
                "val_erank_ratio": gv["erank_ratio"],
                "val_anchor_cos": gv["anchor_cos"],
                "passes_gate": bool(passes),
            })
            if passes and dv < best_score:
                best_score = dv
                best_cfg = cfg
        n_pass = sum(r["passes_gate"] for r in records)
        print(f"[Tune {label}] Selected {best_cfg} on val_bo (val_norm_l2={best_score:.4f}; {n_pass}/{len(records)} passed anti-collapse gates)")
        return best_cfg, records

    cfg_m2, grid_m2 = tune_on_val(x1_w_orig, x2_w_warp, "M2_synth_warp")
    cfg_m3, grid_m3 = tune_on_val(x1_tr, x2_tr, "M3_mass_mined")
    cfg_fixed = (5.0, 2.0, 2.5, 0.001)

    for key, x1_f, x2_f, cfg, grid_rec in [
        ("M2_synth_warp", x1_w_orig, x2_w_warp, cfg_m2, grid_m2),
        ("M2_synth_warp_fixed", x1_w_orig, x2_w_warp, cfg_fixed, None),
        ("M3_mass_mined", x1_tr, x2_tr, cfg_m3, grid_m3),
        ("M3_mass_mined_fixed", x1_tr, x2_tr, cfg_fixed, None),
    ]:
        s_metrics, s_raw = [], []
        for sd in SEEDS:
            mdl = train_reg_adapter(x1_f, x2_f, *cfg, seed=sd, epochs=300, lr=1e-3)
            z1_m = apply_adapter(mdl, e1_std)
            z2_m = apply_adapter(mdl, e2_std)
            mm, rr = eval_fn(key, z1_m, z2_m)
            s_metrics.append(mm)
            s_raw.append(rr)
        agg = aggregate_seeds(s_metrics)
        agg["selected_hparams"] = list(cfg)
        if grid_rec is not None:
            agg["val_grid"] = grid_rec
        results_per_model[key] = agg
        # Keep the seed-0 arrays for the paired drift bootstrap, and average the OOF probabilities over seeds
        avg_r = dict(s_raw[0])
        for k_prob in ["oof_fib_mean", "oof_fib_s1", "oof_fib_p1_both", "oof_fib_p2_both", "oof_emp_any_mean", "dp_fib_hi"]:
            avg_r[k_prob] = np.mean([rr[k_prob] for rr in s_raw], axis=0)
        saved_raw[key] = avg_r

    # --- Bootstrap 95% CIs on disease AUROCs for every primary model ---
    auroc_cis = {}
    for mk in ["M0a_frozen_raw", "M0b_frozen_std", "M1_naive_align", "M2_synth_warp", "M3_mass_mined", "M4a_lin_axis1", "M4b_lin_pca"]:
        r = saved_raw[mk]
        auroc_cis[mk] = {
            "fib_mean_ci95": bootstrap_auroc_ci(y_fib, r["oof_fib_mean"], seed=10),
            "fib_scan1_ci95": bootstrap_auroc_ci(y_fib, r["oof_fib_s1"], seed=11),
            "emp_any_mean_ci95": bootstrap_auroc_ci(y_emp_any, r["oof_emp_any_mean"], seed=12),
        }

    # --- Paired Patient Bootstraps (1,000 resamples) ---
    paired_tests = {}
    comparisons = [
        ("M3_vs_M0b", "M3_mass_mined", "M0b_frozen_std"),
        ("M3_vs_M2", "M3_mass_mined", "M2_synth_warp"),
        ("M2_vs_M0b", "M2_synth_warp", "M0b_frozen_std"),
        ("M4b_vs_M0b", "M4b_lin_pca", "M0b_frozen_std"),
        ("M4a_vs_M0b", "M4a_lin_axis1", "M0b_frozen_std"),
        ("M1_vs_M0b", "M1_naive_align", "M0b_frozen_std"),
    ]
    for label, ma, mb in comparisons:
        ra, rb = saved_raw[ma], saved_raw[mb]
        paired_tests[label] = {
            "drift_test_all35": paired_bootstrap_delta_drift(ra["z1_t35"], ra["z2_t35"], rb["z1_t35"], rb["z2_t35"], seed=101),
            "drift_test_bo15": paired_bootstrap_delta_drift(ra["z1_tbo"], ra["z2_tbo"], rb["z1_tbo"], rb["z2_tbo"], gal_a=ra["z1_t35"], gal_b=rb["z1_t35"], seed=102),
            "drift_test_bflag20": paired_bootstrap_delta_drift(ra["z1_tbf"], ra["z2_tbf"], rb["z1_tbf"], rb["z2_tbf"], gal_a=ra["z1_t35"], gal_b=rb["z1_t35"], seed=103),
            "drift_eval_hi40": paired_bootstrap_delta_drift(
                ra["z1_eval"][eval_meta["dvol_pct"].abs().to_numpy() > 10.0],
                ra["z2_eval"][eval_meta["dvol_pct"].abs().to_numpy() > 10.0],
                rb["z1_eval"][eval_meta["dvol_pct"].abs().to_numpy() > 10.0],
                rb["z2_eval"][eval_meta["dvol_pct"].abs().to_numpy() > 10.0],
                gal_a=ra["z1_eval"], gal_b=rb["z1_eval"], seed=104,
            ),
            "fib_auroc_mean": paired_bootstrap_delta_auroc(y_fib, ra["oof_fib_mean"], rb["oof_fib_mean"], seed=105),
            "fib_auroc_scan1": paired_bootstrap_delta_auroc(y_fib, ra["oof_fib_s1"], rb["oof_fib_s1"], seed=106),
            "emp_any_auroc_mean": paired_bootstrap_delta_auroc(y_emp_any, ra["oof_emp_any_mean"], rb["oof_emp_any_mean"], seed=107),
            "fib_dp_hi40": paired_bootstrap_delta_mean(ra["dp_fib_hi"], rb["dp_fib_hi"], seed=108),
        }

    # --- Save compact JSON results ---
    cohort_info = {
        "split_counts": {k: int(len(v)) for k, v in splits.items()},
        "eval_fib_both_pos": int(y_fib.sum()),
        "eval_emp_any_pos": int(y_emp_any.sum()),
        "eval_emp_both_pos": int(y_emp_both.sum()),
        "train_mfr": manifest.iloc[splits["train_bo"]]["mfr_norm_1"].value_counts().to_dict(),
        "eval_mfr": eval_meta["mfr_norm_1"].value_counts().to_dict(),
        "train_abs_dvol_mean": float(manifest.iloc[splits["train_bo"]]["dvol_pct"].abs().mean()),
        "train_abs_dmass_mean": float(manifest.iloc[splits["train_bo"]]["dmass_pct"].abs().mean()),
        "test_bo_abs_dvol_mean": float(manifest.iloc[splits["test_bo"]]["dvol_pct"].abs().mean()),
        "test_bflag_abs_dvol_mean": float(manifest.iloc[splits["test_bflag"]]["dvol_pct"].abs().mean()),
        "warp_abs_dvol_sim_mean": float(warp_df["dvol_sim_pct"].abs().mean()),
        "warp_abs_dmass_sim_mean": float(warp_df["dmass_sim_pct"].abs().mean()),
        "warp_abs_dmass_bilin_mean": float(warp_df["dmass_bilin_pct"].abs().mean()) if "dmass_bilin_pct" in warp_df.columns else None,
        "seeds": SEEDS,
        "n_bootstrap": N_BOOT,
        "probe_C_primary": 0.1,
    }
    output = {
        "cohort": cohort_info,
        "models": results_per_model,
        "auroc_cis": auroc_cis,
        "paired_bootstrap": paired_tests,
        "multiscale_diagnostic": ms_diag,
    }
    RESULTS_PATH.write_text(json.dumps(output, indent=2))
    print(f"\n[Saved] {RESULTS_PATH}")

    # Pretty summary table
    cols = ["test_bo_norm_l2", "test_bflag_norm_l2", "test_all35_norm_l2", "eval_hi_norm_l2",
            "dvol_ridge_r_t35", "u_ref_r_dvol_t35",
            "fib_auroc_mean", "fib_auroc_scan1", "emp_any_auroc_mean", "fib_dp_hi_mean",
            "fib_flip_hi", "reid_top1_35", "erank_80", "std_mean_ratio_80"]
    print("\n=== SUMMARY TABLE (mean across 3 seeds for neural adapters) ===")
    header = f"{'Model':<22}" + "".join(f"{c[:12]:>13}" for c in cols)
    print(header)
    print("-" * len(header))
    for mk in ["M0a_frozen_raw", "M0b_frozen_std", "M1_naive_align", "M2_synth_warp", "M3_mass_mined", "M4a_lin_axis1", "M4b_lin_pca"]:
        d = results_per_model[mk]["mean"]
        row = f"{mk:<22}" + "".join(f"{d[c]:>13.4f}" for c in cols)
        print(row)

    print("\n=== PAIRED BOOTSTRAP: M3_mass_mined vs M0b_frozen_std ===")
    for k, v in paired_tests["M3_vs_M0b"].items():
        print(f"  {k}: {json.dumps(v)}")
    print("\n=== PAIRED BOOTSTRAP: M4b_lin_pca vs M0b_frozen_std ===")
    for k, v in paired_tests["M4b_vs_M0b"].items():
        print(f"  {k}: {json.dumps(v)}")


def aggregate_seeds(seed_list: list[dict]) -> dict:
    numeric_keys = [k for k, v in seed_list[0].items() if isinstance(v, (int, float))]
    mean_d = {"name": seed_list[0]["name"]}
    std_d = {}
    for k in numeric_keys:
        vals = [d[k] for d in seed_list]
        mean_d[k] = float(np.mean(vals))
        std_d[k] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return {"mean": mean_d, "std": std_d, "seeds": seed_list}


if __name__ == "__main__":
    main()
