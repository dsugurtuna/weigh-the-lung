"""Reusable DICOM / TotalSegmentator SEG voxel analysis utilities for voxel-level lung CT validation."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import highdicom as hd
import numpy as np
import pydicom
from scipy import ndimage
from scipy.ndimage import binary_erosion, binary_fill_holes, label


LOBE_NAMES_CANON = {
    "lung_upper_lobe_left": "upper lobe of lung_left",
    "lung_lower_lobe_left": "lower lobe of lung_left",
    "lung_upper_lobe_right": "upper lobe of lung_right",
    "lung_middle_lobe_right": "middle lobe of right lung",
    "lung_lower_lobe_right": "lower lobe of lung_right",
}


def load_ct_series(series_dir: Path) -> dict[str, Any]:
    """Load a single CT DICOM series sorted strictly by slice position along normal.

    Returns HU volume (float32, shape [Z, Y, X]), voxel spacing [dz, dy, dx] in mm,
    SOPInstanceUID -> slice index mapping, z-positions, and key DICOM header metadata.
    """
    dcm_files = []
    for p in sorted(series_dir.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        try:
            ds_hdr = pydicom.dcmread(str(p), stop_before_pixels=True)
        except Exception:
            continue
        if getattr(ds_hdr, "Modality", None) != "CT":
            continue
        if not hasattr(ds_hdr, "ImagePositionPatient"):
            continue
        dcm_files.append((p, ds_hdr))

    if not dcm_files:
        raise ValueError(f"No CT slices found in {series_dir}")

    # Compute slice normal from ImageOrientationPatient of first slice
    iop = np.array([float(x) for x in dcm_files[0][1].ImageOrientationPatient], dtype=np.float64)
    row_cos, col_cos = iop[:3], iop[3:6]
    normal = np.cross(row_cos, col_cos)
    normal = normal / np.linalg.norm(normal)

    # Sort slices by projection onto slice normal (ascending)
    positioned = []
    for p, hdr in dcm_files:
        ipp = np.array([float(x) for x in hdr.ImagePositionPatient], dtype=np.float64)
        proj = float(np.dot(ipp, normal))
        positioned.append((proj, ipp, p, hdr))
    positioned.sort(key=lambda t: t[0])

    # Deduplicate any identical slice position (rare, keep first)
    dedup = []
    for item in positioned:
        if dedup and abs(item[0] - dedup[-1][0]) < 1e-3:
            continue
        dedup.append(item)
    positioned = dedup

    if len(positioned) < 10:
        raise ValueError(f"Too few CT slices ({len(positioned)}) in {series_dir}")

    projs = np.array([t[0] for t in positioned], dtype=np.float64)
    dz_diffs = np.diff(projs)
    dz = float(np.median(dz_diffs))
    if dz <= 0:
        raise ValueError(f"Non-positive slice spacing {dz} in {series_dir}")

    hdr0 = positioned[0][3]
    dy, dx = [float(x) for x in hdr0.PixelSpacing]
    rows, cols = int(hdr0.Rows), int(hdr0.Columns)

    vol = np.empty((len(positioned), rows, cols), dtype=np.float32)
    sop_to_z: dict[str, int] = {}
    ipp_list = []

    for zi, (proj, ipp, p, _hdr) in enumerate(positioned):
        ds = pydicom.dcmread(str(p))
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        hu = arr * slope + intercept
        vol[zi] = hu
        sop_to_z[str(ds.SOPInstanceUID)] = zi
        ipp_list.append(ipp)

    # Check if slices are non-uniform (just record max deviation)
    max_dz_dev = float(np.max(np.abs(dz_diffs - dz))) if len(dz_diffs) else 0.0

    meta = {
        "n_slices": len(positioned),
        "rows": rows,
        "cols": cols,
        "dz_mm": dz,
        "dy_mm": dy,
        "dx_mm": dx,
        "voxel_vol_ml": float(dz * dy * dx / 1000.0),
        "max_dz_dev_mm": max_dz_dev,
        "mfr": str(getattr(hdr0, "Manufacturer", "")).strip(),
        "model": str(getattr(hdr0, "ManufacturerModelName", "")).strip(),
        "kernel": str(getattr(hdr0, "ConvolutionKernel", "")).strip(),
        "slice_thickness": float(getattr(hdr0, "SliceThickness", dz)),
        "kvp": float(getattr(hdr0, "KVP", np.nan)),
        "study_date": str(getattr(hdr0, "StudyDate", "")).strip(),
        "study_time": str(getattr(hdr0, "StudyTime", "")).strip(),
        "acq_time": str(getattr(hdr0, "AcquisitionTime", "")).strip(),
        "series_time": str(getattr(hdr0, "SeriesTime", "")).strip(),
        "series_number": str(getattr(hdr0, "SeriesNumber", "")).strip(),
        "series_uid": str(getattr(hdr0, "SeriesInstanceUID", "")).strip(),
        "study_uid": str(getattr(hdr0, "StudyInstanceUID", "")).strip(),
        "rescale_intercept": float(getattr(hdr0, "RescaleIntercept", 0.0)),
        "rescale_slope": float(getattr(hdr0, "RescaleSlope", 1.0)),
        "pixel_padding": getattr(hdr0, "PixelPaddingValue", None),
        "ct_min_hu": float(np.min(vol)),
        "ct_max_hu": float(np.max(vol)),
    }

    return {
        "volume": vol,
        "spacing_mm": np.array([dz, dy, dx], dtype=np.float64),
        "sop_to_z": sop_to_z,
        "projs": projs,
        "ipps": np.array(ipp_list, dtype=np.float64),
        "row_cos": row_cos,
        "col_cos": col_cos,
        "normal": normal,
        "meta": meta,
    }


def _classify_seg_label(seg_desc: Any) -> str | None:
    """Map TotalSegmentator SegmentDescription attributes to canonical ROI key."""
    label_str = str(getattr(seg_desc, "SegmentLabel", "") or "").lower().strip()
    desc_str = str(getattr(seg_desc, "SegmentDescription", "") or "").lower().strip()
    s = f"{label_str} {desc_str}"
    if "trachea" in s:
        return "trachea"
    if "aorta" in s and "inferior" not in s and "superior" not in s:
        # Exclude pulmonary artery or aorta variants if any
        if "pulmonary" not in s and "coronary" not in s:
            return "aorta"
    if "upper lobe" in s and "left" in s:
        return "lobe_ul_l"
    if "lower lobe" in s and "left" in s:
        return "lobe_ll_l"
    if "upper lobe" in s and "right" in s:
        return "lobe_ul_r"
    if "middle lobe" in s and "right" in s:
        return "lobe_ml_r"
    if "lower lobe" in s and "right" in s:
        return "lobe_ll_r"
    return None


def load_totalseg_masks(seg_dir: Path, ct_info: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read TotalSegmentator DICOM SEG and align slice-for-slice with loaded CT volume.

    Matches every frame first by ReferencedSOPInstanceUID (DerivationImageSequence or
    SourceImageSequence), falling back to physical ImagePositionPatient projection onto
    CT slice normal. Returns boolean masks [Z, Y, X] for the 5 lobes, trachea, and aorta.
    """
    seg_files = [p for p in sorted(seg_dir.rglob("*")) if p.is_file() and not p.name.startswith(".")]
    seg_path = None
    for p in seg_files:
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True)
            if getattr(ds, "Modality", None) == "SEG":
                seg_path = p
                break
        except Exception:
            continue
    if seg_path is None:
        raise ValueError(f"No SEG DICOM found in {seg_dir}")

    seg = hd.seg.segread(str(seg_path))
    vol_shape = ct_info["volume"].shape
    sop_to_z = ct_info["sop_to_z"]
    projs = ct_info["projs"]
    normal = ct_info["normal"]
    dz = float(ct_info["spacing_mm"][0])

    # Identify target segment numbers
    segnum_to_key: dict[int, str] = {}
    all_labels = []
    for sd in seg.SegmentSequence:
        snum = int(sd.SegmentNumber)
        lbl = str(getattr(sd, "SegmentLabel", ""))
        desc = str(getattr(sd, "SegmentDescription", ""))
        all_labels.append((snum, lbl))
        key = _classify_seg_label(sd)
        if key is not None:
            segnum_to_key[snum] = key

    masks = {k: np.zeros(vol_shape, dtype=bool) for k in set(segnum_to_key.values())}

    # Align frame by frame using PerFrameFunctionalGroupsSequence
    pffg = seg.PerFrameFunctionalGroupsSequence
    pixel_array = seg.pixel_array
    if pixel_array.ndim == 2:
        pixel_array = pixel_array[np.newaxis, :, :]

    # Verify rows/cols match CT
    if pixel_array.shape[1] != vol_shape[1] or pixel_array.shape[2] != vol_shape[2]:
        raise ValueError(f"SEG shape {pixel_array.shape[1:]} != CT shape {vol_shape[1:]}")

    # Determine physical orientation of SEG frames relative to CT (row_cos, col_cos)
    ct_row_cos = ct_info["row_cos"]
    ct_col_cos = ct_info["col_cos"]
    shared_iop = None
    if hasattr(seg, "SharedFunctionalGroupsSequence") and len(seg.SharedFunctionalGroupsSequence) > 0:
        sfg = seg.SharedFunctionalGroupsSequence[0]
        if hasattr(sfg, "PlaneOrientationSequence") and len(sfg.PlaneOrientationSequence) > 0:
            shared_iop = np.array([float(x) for x in sfg.PlaneOrientationSequence[0].ImageOrientationPatient], dtype=np.float64)

    def _orient_frame(frame: np.ndarray, fg: Any) -> tuple[np.ndarray, bool, bool]:
        iop = shared_iop
        if iop is None and hasattr(fg, "PlaneOrientationSequence") and len(fg.PlaneOrientationSequence) > 0:
            iop = np.array([float(x) for x in fg.PlaneOrientationSequence[0].ImageOrientationPatient], dtype=np.float64)
        if iop is None:
            return frame, False, False
        sr, sc = iop[:3], iop[3:6]
        dr = float(np.dot(sr, ct_row_cos))
        dc = float(np.dot(sc, ct_col_cos))
        if abs(dr) < 0.9 or abs(dc) < 0.9:
            raise ValueError(f"Non-axis-aligned SEG vs CT orientation: dot_row={dr:.3f}, dot_col={dc:.3f}")
        fx = dr < 0
        fy = dc < 0
        if fy:
            frame = frame[::-1, :]
        if fx:
            frame = frame[:, ::-1]
        return frame, fx, fy

    matched_by_uid = 0
    matched_by_ipp = 0
    unmatched = 0
    max_ipp_err = 0.0
    n_flipped_y = 0
    n_flipped_x = 0

    for fi, fg in enumerate(pffg):
        seg_num = int(fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        if seg_num not in segnum_to_key:
            continue
        key = segnum_to_key[seg_num]

        zi = None
        # Method 1: ReferencedSOPInstanceUID via DerivationImageSequence -> SourceImageSequence
        ref_uid = None
        if hasattr(fg, "DerivationImageSequence") and len(fg.DerivationImageSequence) > 0:
            dis = fg.DerivationImageSequence[0]
            if hasattr(dis, "SourceImageSequence") and len(dis.SourceImageSequence) > 0:
                ref_uid = str(dis.SourceImageSequence[0].ReferencedSOPInstanceUID)
        if ref_uid is not None and ref_uid in sop_to_z:
            zi = sop_to_z[ref_uid]
            matched_by_uid += 1
        elif hasattr(fg, "PlanePositionSequence") and len(fg.PlanePositionSequence) > 0:
            ipp = np.array([float(x) for x in fg.PlanePositionSequence[0].ImagePositionPatient], dtype=np.float64)
            p = float(np.dot(ipp, normal))
            idx = int(np.argmin(np.abs(projs - p)))
            err = abs(float(projs[idx] - p))
            if err <= max(0.5 * dz, 0.5):
                zi = idx
                matched_by_ipp += 1
                max_ipp_err = max(max_ipp_err, err)
            else:
                unmatched += 1
        else:
            unmatched += 1

        if zi is not None:
            frame = pixel_array[fi] > 0
            frame, fx, fy = _orient_frame(frame, fg)
            if fx:
                n_flipped_x += 1
            if fy:
                n_flipped_y += 1
            masks[key][zi] |= frame

    # Sanity check orientation vs IPP for UID-matched frames
    align_info = {
        "seg_segments_found": sorted(segnum_to_key.values()),
        "n_total_segments_in_file": len(all_labels),
        "matched_by_uid": matched_by_uid,
        "matched_by_ipp": matched_by_ipp,
        "unmatched": unmatched,
        "max_ipp_err_mm": max_ipp_err,
        "n_flipped_x": n_flipped_x,
        "n_flipped_y": n_flipped_y,
    }
    return masks, align_info


def extract_rider_lung_mask(volume: np.ndarray, spacing_mm: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract bilateral thorax lung mask purely from HU + 3D morphology (for RIDER CT).

    Steps:
      1. Ignore circular FOV padding (HU <= -1500).
      2. Body: voxels above -320 HU, largest 3D connected component (this drops the CT table),
         then fill 2D holes per axial slice. That gives a solid thorax silhouette.
      3. Lung candidates: voxels inside the silhouette with HU in (-1100, -200), so emphysema
         and fibrosis are both kept.
      4. Keep the largest 3D connected components of at least 400 mL (at most 2: left and right
         lung, or 1 if they touch at the anterior junction).
      5. Fill 2D holes per axial slice, so dense vessels, nodules and reticulation inside the lung stay in.

    The trachea is not trimmed. The caller checks that the median total lung volume is in [3000, 7500] mL.
    """
    z, y, x = volume.shape
    vox_ml = float(spacing_mm[0] * spacing_mm[1] * spacing_mm[2] / 1000.0)

    # Guard against circular FOV padding (e.g., -2000 or -3024 outside FOV circle)
    valid_fov = volume > -1500.0

    # Body seed: anything above -320 HU (soft tissue and bone)
    body_mask = np.zeros_like(volume, dtype=bool)
    non_air = (volume > -320.0) & valid_fov
    # The largest 3D component of non_air drops the CT table
    lbl_body, n_body = label(non_air)
    if n_body > 0:
        sizes_body = np.bincount(lbl_body.ravel())
        sizes_body[0] = 0
        main_body = lbl_body == int(np.argmax(sizes_body))
    else:
        raise ValueError("Failed to find body component in RIDER CT")

    # Fill 2D holes inside main_body per slice -> gives solid thorax silhouette including lungs & mediastinum
    for zi in range(z):
        if main_body[zi].any():
            body_mask[zi] = binary_fill_holes(main_body[zi])

    # Inside solid body silhouette, lung air/parenchyma is HU < -200 (and > -1100)
    lung_cand = body_mask & (volume > -1100.0) & (volume < -200.0)

    # Remove tiny noise and stomach gas: keep 3D CCs of at least 400 mL (at most the top 2).
    # A trachea that joins the lung at the carina is not trimmed. It is only ~30-50 mL (~0.8% of lung).
    lbl_l, n_l = label(lung_cand)
    if n_l == 0:
        raise ValueError("No lung candidates found in RIDER CT")
    sizes_l = np.bincount(lbl_l.ravel())
    sizes_l[0] = 0
    order = np.argsort(sizes_l)[::-1]
    keep_ids = []
    for cid in order[:4]:
        vol_ml = sizes_l[cid] * vox_ml
        if vol_ml >= 400.0 and len(keep_ids) < 2:
            keep_ids.append(int(cid))
    if not keep_ids:
        keep_ids = [int(order[0])]
    lung_mask = np.isin(lbl_l, keep_ids)

    # Fill 2D internal holes (vessels, dense nodules, dense fibrosis bands) per axial slice
    for zi in range(z):
        if lung_mask[zi].any():
            lung_mask[zi] = binary_fill_holes(lung_mask[zi])

    total_ml = float(lung_mask.sum() * vox_ml)
    info = {
        "n_kept_components": len(keep_ids),
        "component_vols_ml": [float(sizes_l[cid] * vox_ml) for cid in keep_ids],
        "total_vol_ml": total_ml,
    }
    return lung_mask, info


def measure_outside_corner_air(volume: np.ndarray) -> dict[str, float]:
    """Measure outside-body background air HU safely excluding CT table, body, and FOV padding.

    Takes 40x40 corner boxes across the middle 50% of Z slices, excludes circular FOV padding
    (HU < -1500 or exact padding sentinel like -2048/-3024 if flat) and any non-air voxels (HU > -800).
    """
    z, y, x = volume.shape
    z0, z1 = int(0.25 * z), int(0.75 * z)
    margin = 16
    box = 48
    # Top-left and top-right corners (avoids the scanner table at the bottom of the FOV)
    tl = volume[z0:z1, margin : margin + box, margin : margin + box]
    tr = volume[z0:z1, margin : margin + box, x - margin - box : x - margin]
    vals = np.concatenate([tl.ravel(), tr.ravel()])

    # First check if corners lie in circular FOV padding (many exact repeated values <= -1500)
    # Try slightly further inward if >50% are <= -1500
    in_fov = vals[(vals > -1500.0) & (vals < -800.0)]
    if len(in_fov) < 5000:
        # Fallback: sample upper 25% of image, excluding body/table (> -800) and FOV padding (<= -1500)
        upper = volume[z0:z1, : int(0.25 * y), :]
        in_fov = upper[(upper > -1500.0) & (upper < -800.0)]
    if len(in_fov) < 1000:
        # Last resort: any voxel in [-1400, -850] outside body in top half (avoiding lung by checking y < 0.2*y or x edge)
        edge = np.concatenate([volume[z0:z1, :, :60].ravel(), volume[z0:z1, :, -60:].ravel()])
        in_fov = edge[(edge > -1500.0) & (edge < -800.0)]

    if len(in_fov) == 0:
        return {"corner_air_n": 0, "corner_air_mean_hu": float("nan"), "corner_air_median_hu": float("nan"), "corner_air_p10_hu": float("nan"), "corner_air_iqr_hu": float("nan"), "corner_air_min_hu": float("nan")}

    # Padding spikes (e.g. at -1024) are not excluded. The raw distribution is reported as it is.
    p10, p25, p50, p75 = np.percentile(in_fov, [10, 25, 50, 75])
    return {
        "corner_air_n": int(len(in_fov)),
        "corner_air_mean_hu": float(np.mean(in_fov)),
        "corner_air_median_hu": float(p50),
        "corner_air_p10_hu": float(p10),
        "corner_air_iqr_hu": float(p75 - p25),
        "corner_air_min_hu": float(np.min(in_fov)),
        "corner_air_pct_below_m1025": float(100.0 * np.mean(in_fov < -1025.0)),
    }


def measure_roi_stats(volume: np.ndarray, mask: np.ndarray | None, erode_iters: int = 0) -> dict[str, float]:
    """Compute mean/median/p10/IQR/min/vol for a 3D boolean mask, optionally 3D-eroded."""
    if mask is None or not mask.any():
        return {"n_vox": 0, "mean": float("nan"), "median": float("nan"), "p10": float("nan"), "p90": float("nan"), "iqr": float("nan"), "min": float("nan"), "max": float("nan")}
    use_mask = mask
    if erode_iters > 0:
        er = binary_erosion(mask, iterations=erode_iters)
        # Keep eroded only if enough voxels remain (>= 100)
        if er.sum() >= 100:
            use_mask = er
        elif erode_iters > 1:
            er1 = binary_erosion(mask, iterations=1)
            if er1.sum() >= 50:
                use_mask = er1
    vals = volume[use_mask]
    p10, p25, p50, p75, p90 = np.percentile(vals, [10, 25, 50, 75, 90])
    return {
        "n_vox": int(len(vals)),
        "eroded_used": bool(use_mask is not mask),
        "mean": float(np.mean(vals)),
        "median": float(p50),
        "p10": float(p10),
        "p90": float(p90),
        "iqr": float(p75 - p25),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
    }


def compute_lung_and_band_metrics(
    hu_vals: np.ndarray,
    vox_vol_ml: float,
    prefix: str,
) -> dict[str, float]:
    """Compute total volume, mass, mean HU, and 3 published ILD/fibrosis voxel proxy bands."""
    vol_ml = float(len(hu_vals) * vox_vol_ml)
    dens = (hu_vals + 1000.0) / 1000.0
    mass_g = float(np.sum(dens) * vox_vol_ml)
    mean_hu = float(np.mean(hu_vals))
    out = {
        f"{prefix}_vol_ml": vol_ml,
        f"{prefix}_mass_g": mass_g,
        f"{prefix}_mean_hu": mean_hu,
        f"{prefix}_density_g_ml": mass_g / vol_ml if vol_ml > 0 else float("nan"),
    }
    bands = {
        "haa": (-600.0, -250.0),      # MESA / Podolanczuk 2017 High-Attenuation Area
        "dense": (-500.0, -100.0),    # Dense reticular / fibrotic band
        "broad": (-700.0, -250.0),    # Broad ILD band
    }
    for bname, (lo, hi) in bands.items():
        bm = (hu_vals >= lo) & (hu_vals <= hi)
        b_vox = int(bm.sum())
        b_vol_ml = float(b_vox * vox_vol_ml)
        b_mass_g = float(np.sum(dens[bm]) * vox_vol_ml) if b_vox > 0 else 0.0
        out[f"{prefix}_{bname}_vol_ml"] = b_vol_ml
        out[f"{prefix}_{bname}_pct_vol"] = float(100.0 * b_vol_ml / vol_ml) if vol_ml > 0 else float("nan")
        out[f"{prefix}_{bname}_mass_g"] = b_mass_g
        out[f"{prefix}_{bname}_vol_per_g"] = float(b_vol_ml / mass_g) if mass_g > 0 else float("nan")
        out[f"{prefix}_{bname}_mass_pct_mass"] = float(100.0 * b_mass_g / mass_g) if mass_g > 0 else float("nan")
    return out


def analyze_nlst_scan(ct_dir: Path, seg_dir: Path, compute_corner_air: bool = True) -> dict[str, Any]:
    """Full single-scan extraction for NLST CT + TotalSegmentator SEG."""
    ct = load_ct_series(ct_dir)
    masks, align = load_totalseg_masks(seg_dir, ct)
    vol = ct["volume"]
    vox_ml = ct["meta"]["voxel_vol_ml"]

    lobe_keys = ["lobe_ul_l", "lobe_ll_l", "lobe_ul_r", "lobe_ml_r", "lobe_ll_r"]
    missing_lobes = [k for k in lobe_keys if k not in masks or not masks[k].any()]
    if missing_lobes:
        raise ValueError(f"Missing lobes in SEG: {missing_lobes}")

    # Combine 5 lobes as union (also record per-lobe sums to compare exact PyRadiomics sum)
    lung_mask = np.zeros_like(masks[lobe_keys[0]], dtype=bool)
    lobe_vol_sum_ml = 0.0
    lobe_hu_wsum = 0.0
    for k in lobe_keys:
        mk = masks[k]
        lung_mask |= mk
        lv = float(mk.sum() * vox_ml)
        lobe_vol_sum_ml += lv
        lobe_hu_wsum += float(np.sum(vol[mk]) * vox_ml)

    lung_hu = vol[lung_mask].astype(np.float64)

    # Air & blood ROI stats (raw and 3D-eroded)
    trach_raw = measure_roi_stats(vol, masks.get("trachea"), erode_iters=0)
    trach_ero = measure_roi_stats(vol, masks.get("trachea"), erode_iters=2)
    aorta_raw = measure_roi_stats(vol, masks.get("aorta"), erode_iters=0)
    aorta_ero = measure_roi_stats(vol, masks.get("aorta"), erode_iters=2)
    corner = measure_outside_corner_air(vol) if compute_corner_air else {}

    row: dict[str, Any] = {}
    row.update(ct["meta"])
    row.update({f"align_{k}": v for k, v in align.items() if k != "seg_segments_found"})
    row["lobe_union_vol_ml"] = float(lung_mask.sum() * vox_ml)
    row["lobe_sum_vol_ml"] = lobe_vol_sum_ml
    row["lobe_sum_mean_hu"] = lobe_hu_wsum / lobe_vol_sum_ml if lobe_vol_sum_ml > 0 else float("nan")

    for tag, st in [("trach_raw", trach_raw), ("trach_ero", trach_ero), ("aorta_raw", aorta_raw), ("aorta_ero", aorta_ero)]:
        for k, v in st.items():
            row[f"{tag}_{k}"] = v
    row.update(corner)

    # Compute raw voxel metrics
    row.update(compute_lung_and_band_metrics(lung_hu, vox_ml, "raw"))

    # Compute 1-point air-calibrated voxel metrics (using eroded trachea median when available, else raw median)
    air_ref = trach_ero["median"] if np.isfinite(trach_ero["median"]) else trach_raw["median"]
    if np.isfinite(air_ref):
        hu_air1 = lung_hu - air_ref - 1000.0
        row["air1_ref_hu"] = float(air_ref)
        row.update(compute_lung_and_band_metrics(hu_air1, vox_ml, "air1"))

    # Also compute 1-point using raw trachea median (matches PyRadiomics formula exactly)
    if np.isfinite(trach_raw["median"]):
        hu_air1_py = lung_hu - trach_raw["median"] - 1000.0
        row["air1_py_mass_g"] = float(np.sum((hu_air1_py + 1000.0) / 1000.0) * vox_ml)

    # Compute 2-point air+blood calibrated voxel metrics (eroded trachea -> -1000, eroded aorta -> +40)
    blood_ref = aorta_ero["median"] if np.isfinite(aorta_ero["median"]) else aorta_raw["median"]
    if np.isfinite(air_ref) and np.isfinite(blood_ref) and (blood_ref - air_ref) >= 500.0:
        hu_2pt = -1000.0 + (lung_hu - air_ref) * 1040.0 / (blood_ref - air_ref)
        row["cal2_air_ref_hu"] = float(air_ref)
        row["cal2_blood_ref_hu"] = float(blood_ref)
        row.update(compute_lung_and_band_metrics(hu_2pt, vox_ml, "cal2"))

    # Also compute corner-air calibrated mass (most useful for the Cohort C Toshiba audit)
    if compute_corner_air and np.isfinite(corner.get("corner_air_median_hu", np.nan)):
        c_air = corner["corner_air_median_hu"]
        row["corner_cal_mass_g"] = float(np.sum((lung_hu - c_air) / 1000.0) * vox_ml)

    return row


def analyze_rider_scan(ct_dir: Path) -> dict[str, Any]:
    """Full single-scan extraction for RIDER Lung CT (HU-threshold bilateral lung mask)."""
    ct = load_ct_series(ct_dir)
    vol = ct["volume"]
    spacing = ct["spacing_mm"]
    vox_ml = ct["meta"]["voxel_vol_ml"]
    lung_mask, linfo = extract_rider_lung_mask(vol, spacing)
    lung_hu = vol[lung_mask].astype(np.float64)
    corner = measure_outside_corner_air(vol)

    row: dict[str, Any] = {}
    row.update(ct["meta"])
    row["rider_n_comp"] = linfo["n_kept_components"]
    row["rider_mask_vol_ml"] = linfo["total_vol_ml"]
    row.update(corner)
    row.update(compute_lung_and_band_metrics(lung_hu, vox_ml, "raw"))

    # Corner-air calibrated metrics for RIDER too
    if np.isfinite(corner.get("corner_air_median_hu", np.nan)):
        hu_air1 = lung_hu - corner["corner_air_median_hu"] - 1000.0
        row["air1_ref_hu"] = float(corner["corner_air_median_hu"])
        row.update(compute_lung_and_band_metrics(hu_air1, vox_ml, "air1"))

    return row


def safe_rmtree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
