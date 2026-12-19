# Technical Report: Weigh the Lung

This report holds the full methods and every table behind the [README](../README.md). It has three parts:

1. 39,330 yearly scan pairs from 22,111 patients in NLST, analysed from public measurement tables.
2. A check on the raw images of 172 scans: 140 from NLST and 32 same-day repeat scans from RIDER Lung CT.
3. A pilot with the CT-FM model on 400 NLST scans and 140 synthetic warps.

Full citations and licences are in [DATA_SOURCES.md](../DATA_SOURCES.md).

A few terms used below:

- **rSD** is the robust standard deviation: 1.4826 times the median absolute deviation of the percent change between two scans.
- **G/S/P** means GE, Siemens and Philips scanners.
- **HAA** means high attenuation areas: lung voxels between -600 and -250 HU.
- `fibrosis61_both` (or `fib61`) means the NLST readers recorded abnormality code 61 on both scans of a pair.
- `breath_one_only` means the readers flagged a submaximal breath hold on exactly one scan of a pair.

## Key findings

1. **Mass is steadier than volume when the breath changes.** On G/S/P same-scanner pairs (n = 26,962), the yearly rSD is **7.24%** for lung volume and **3.95%** for lung mass (1.83 times lower). Changes above 10% fall from **24.55%** of pairs to **4.37%** (5.6 times fewer). On pairs with one flagged weak breath (n = 251), rSD falls from **21.95%** to **5.27%** (4.17 times lower, slope -1.016).
2. **Air HU drift breaks raw mass on Toshiba Aquilion.** On Toshiba same-scanner pairs (n = 2,431), raw mass rSD rises to **16.46%**, and **52.86%** of pairs change by more than 10%. Setting the trachea median to -1000 HU brings rSD down to **5.70%**. A two-point fix (trachea median to -1000 HU, aorta median to +40 HU) brings it to **5.11%**, with **8.14%** of pairs above 10% (slope -0.977). Applying the fix to Toshiba pairs only cuts mass changes above 10% across all same-kernel pairs from **9.15%** to **6.39%**. The G/S/P results do not change.
3. **In the raw images, the numerator carries 56.5% of the breath effect.** Dividing HAA by lung mass instead of lung volume removes the denominator part. In Cohort A (n = 40) the relative rSD falls from **31.5% to 16.2%**, in Cohort B (n = 20) from **63.0% to 41.0%**, and in Cohort D (n = 16) from **9.5% to 4.1%**. On pooled breath swings (A_hi plus B, n = 45), **56.5%** of the variance of Δlog HAA% comes from the numerator (V_HAA, slope -1.21, r = -0.94) and **43.5%** from the denominator. HU calibration leaves this share almost unchanged (**55.8%** with the one-point fix, **56.0%** with the two-point fix).
4. **The CT-FM adapter pilot is mixed.** Pairs picked by mass (large volume change, small mass change) teach a frozen CT-FM encoder (`SegResEncoder`, 77.76M parameters) something that synthetic warps do not. With 70 training pairs, a residual MLP (M3) removes most of the breath signal. The Ridge probe for volume change falls from r = +0.537 to **+0.070**, against **+0.633** for synthetic warps. M3 also lowers the distance between paired scans on every held-out split (p <= 0.014). But single-scan `fibrosis61` AUROC drops from 0.673 to 0.580 (p = 0.020).

## 1. NLST table analysis (39,330 pairs)

### Cohort and checks

- **125,936** CT series from **26,193** patients have all five lung lobes with a finite positive volume and a finite mean HU. The measurements are TotalSegmentator v1.5.6 PyRadiomics tables (Zenodo `13900142`, MD5 `fce128321e6d6fbd6771e1a90d6891b6`).
- I joined them to the `idc-index` v26 metadata and to the open NLST clinical tables (`nlst_screen`, `nlst_ctab`, `nlst_ctabc`, `nlst_prsn`). **99.99%** of patient-years matched.
- The anonymised `StudyDate` maps exactly to the year in `SeriesDescription`: `1999-01-02` (T0), `2000-01-02` (T1), `2001-01-02` (T2). The true time between scans comes from `nlst_prsn.scr_days0/1/2`. The median is **364 days** (5th to 95th percentile: 303 to 455 days).
- Across all **125,936** valid scans, the median lung volume is **5,430.7 mL** (5th to 95th percentile: 3,569.6 to 7,898.7), the median mass is **876.6 g** (606.3 to 1,213.2), the median mean HU is **-839.5** (-886.1 to -770.0), and the median density is **0.1605 g/mL**.
- I kept one scan per `(PatientID, study_yr)`. The choice prefers the same `(scanner_id, kernel_norm)` across years, then soft or standard kernels, then the thinnest slice, then the largest `instanceCount`.
- Pairs are scans from two years in a row with the same `ConvolutionKernel`, 270 to 460 days apart. I dropped pairs with `ctdxqual_inadeqimg == '1'` (396 pairs) and `ctdxqual == '3'` (1 patient-year). That leaves **39,330** pairs from **22,111** patients. **29,393** pairs use the same scanner model on both scans. In the other **9,937** the scanner model changed.
- Across 71,201 deduplicated scans, the slope of log(density) against log(volume) is **-0.5073** (95% CI -0.5160 to -0.4977, R^2 = 0.3114).
- For the model pilot I pulled out breath-only pairs: |ΔV| > 10% and |ΔM| < 3%. There are **3,371** among consecutive yearly pairs (5,113 if T0 to T2 pairs are included, and 3,292 among G/S/P same-scanner pairs).

### Volume against mass, and the HU fix

Each cell shows three numbers:

- the rSD of the percent change,
- the share of pairs that change by more than 10%,
- the share of pairs where a scar that fills 20% of the lung and does not change would still seem to move by 2 percentage points or more.

The first column gives the group, its size and the same three numbers for lung volume. The other columns are for lung mass:

- **Raw mass:** no HU correction.
- **1-pt:** air is set to -1000 HU, using the trachea median (`T.Med`) or the trachea 10th percentile (`T.P10`).
- **2-pt:** air is set to -1000 HU and aorta blood (`Ao`) to +40 HU.
- **univ:** the fix is applied to every pair. **cond (Toshiba):** it is applied to Toshiba pairs only.

| Group (pairs; volume rSD / >10% / false >=2 pp) | Raw mass | 1-pt `T.Med`, univ | 1-pt `T.P10`, univ | 2-pt `T.Med+Ao`, univ | 2-pt `T.P10+Ao`, univ | **2-pt `T.Med+Ao`, cond (Toshiba)** |
|---|---:|---:|---:|---:|---:|---:|
| All same-kernel pairs (`39,330`; 7.38% / 25.11% / 25.24%) | 4.58% / 9.15% / 9.28% | 5.70% / 14.56% / 15.88% | 4.49% / 9.72% / 10.42% | 5.36% / 12.16% / 13.52% | 4.32% / 8.10% / 8.78% | **4.41% / 6.39% / 6.61%** |
| G/S/P, same scanner (`26,962`; 7.24% / 24.55% / 24.63%) | **3.95% / 4.36% / 4.79%** | 4.72% / 7.79% / 8.46% | 3.91% / 4.23% / 4.58% | 4.58% / 7.13% / 7.88% | 3.84% / 3.86% / 4.29% | **3.95% / 4.36% / 4.79%** |
| Toshiba, same scanner (`2,431`; 6.43% / 19.54% / 19.46%) | 16.46% / 52.86% / 52.53% | 5.70% / 9.95% / 10.32% | 25.74% / 56.07% / 56.11% | **5.11% / 8.14% / 9.38%** | 19.75% / 53.89% / 53.64% | **5.11% / 8.14% / 9.38%** |
| Changed model, same kernel (`9,937`; 7.96% / 27.98% / 28.32%) | 5.90% / 11.47% / 10.89% | 8.10% / 34.02% / 37.35% | 5.42% / 13.25% / 15.07% | 7.09% / 26.77% / 29.83% | 4.85% / 8.37% / 9.99% | 5.90% / 11.47% / 10.89% |
| Volume almost unchanged, `\|ΔV\|<2%`, G/S/P (`6,415`; 1.43% / 0% / 0%) | 3.70% / 3.20% / 3.66% | 4.38% / 6.33% / 7.14% | 3.43% / 2.82% / 3.09% | 4.24% / 5.83% / 6.58% | 3.39% / 2.43% / 2.79% | 3.70% / 3.20% / 3.66% |
| One weak breath, `breath_one_only` (`251`; 21.95% / 61.35% / 60.16%) | 5.27% / 11.95% / 12.75% | 6.07% / 18.73% / 20.72% | 5.35% / 12.35% / 11.16% | 6.37% / 17.93% / 19.52% | 5.39% / 11.55% / 10.76% | **5.15% / 11.95% / 12.75%** |
| `fibrosis61_both`, G/S/P, same scanner (`4,175`; 6.50% / 20.62% / 20.98%) | 3.85% / 4.17% / 4.57% | 4.68% / 7.50% / 7.81% | 3.81% / 4.27% / 4.70% | 4.52% / 6.83% / 7.45% | 3.70% / 3.69% / 4.29% | 3.85% / 4.17% / 4.57% |

The G/S/P row shows 4.36% for raw mass, and the key findings say 4.37%. Both are right. This table drops 3 pairs with a non-positive density. [analysis_summary.json](../analysis_summary.json) counts all 26,962 pairs.

**A trap with the trachea 10th percentile.** Used on every pair, `T.P10` looks tight on G/S/P scanners (3.84% with the two-point fix). That is only because these scanners clip air at -1000 or -1024 HU, so the 10th percentile sits on the floor. It also shifts the baseline density up (0.1642 to 0.1756 g/mL) and moves the Δlog(ρ)/Δlog(V) slope from -0.910 to -0.866. Toshiba scanners do not clip (in 91.2% of pairs both scans are unclipped, and 8.8% are mixed). There `T.P10` follows the low noise tail (median -1071 HU, rSD of the change 60.8 HU) and pushes mass rSD up to **25.74%** (1-pt) and **19.75%** (2-pt).

**Rule:** use the two-point fix on both scans of a pair when the scanner is Toshiba or Canon, or when either scan has `Trachea.Min < -1025 HU`. Take the air value from the inside of the trachea, away from the wall.

The full machine-readable results are in [analysis_summary.json](../analysis_summary.json) and [hu_calibration_results.json](../voxel_study/data/hu_calibration_results.json).

![NLST lung volume against lung mass](../nlst_mass_vs_volume.png)

Panel D uses 26,946 of the 26,962 G/S/P same-scanner pairs. The other 16 have no trachea segmentation in at least one scan. Across all 39,330 pairs, 19 are missing a trachea. None are missing among the 2,431 Toshiba same-scanner pairs.

## 2. Raw image check (172 scans)

### Cohorts and the orientation fix

- **Cohort A** (`fibrosis61_both`, G/S/P same scanner): 40 pairs. 25 have |ΔV| > 10% and 15 have |ΔV| < 5%.
- **Cohort B** (`breath_one_only`, G/S/P): 20 pairs.
- **Cohort C** (Toshiba Aquilion same scanner): 10 pairs (8 with kernel FC51, 2 with FC10).
- **Cohort D** (RIDER Lung CT same-day repeats): 16 patients, both scans with the `STANDARD` kernel and 1.25 mm slices, taken 5.8 to 15.3 minutes apart (median 8.9 minutes).
- **DICOM SEG orientation fix** (`dicom_utils.py`): all 140 TotalSegmentator SEG files for NLST store `ImageOrientationPatient = [1, 0, 0, 0, -1, 0]`. The source CTs store `[1, 0, 0, 0, 1, 0]`. So the masks are flipped unless you line them up. I aligned them with the exact row and column direction cosines and matched the frames by `ReferencedSOPInstanceUID`. After that, the largest volume error against the published tables was **0.05694%**, the largest mean HU error was **0.00032 HU**, and no frame was left unmatched.
- The extracted numbers are in [voxel_metrics_all.csv](../voxel_study/data/voxel_metrics_all.csv). They hold no images and only public, de-identified IDs. The full summary is in [voxel_summary.json](../voxel_study/voxel_summary.json).

### HAA stability under four definitions

Each cell is the relative rSD of the change between the two scans. The number in brackets is the share of pairs that move by 2 percentage points or more. The per gram volume column is rescaled with the cohort's median lung density, so it reads in the same units as the first column. The first column also gives the rSD of lung volume and lung mass for that cohort.

| Cohort (volume rSD / mass rSD) | HAA as % of lung volume | HAA volume in mL | HAA volume per gram of lung | HAA mass per gram of lung |
|---|---:|---:|---:|---:|
| A: `fib61_both` all (`n = 40`, 16.77% / 3.78%) | 31.5% (30.0%) | 17.9% | **16.2% (2.5%)** | **15.5%** |
| A_hi: `\|ΔV\|>10%` (`n = 25`, 22.96% / 3.11%) | 38.8% (40.0%) | 24.4% | **23.3% (4.0%)** | **23.8%** |
| A_lo: `\|ΔV\|<5%` (`n = 15`, 1.67% / 6.43%) | 7.5% (13.3%) | 6.3% | **5.2% (0.0%)** | **4.6%** |
| B: `breath_one_only` (`n = 20`, 30.54% / 4.15%) | 63.0% (65.0%) | 37.2% | **41.0% (55.0%)** | **40.0%** |
| D: RIDER same-day (`n = 16`, 5.93% / 2.08%) | 9.5% (12.5%) | 5.6% | **4.1% (0.0%)** | **4.2%** |
| C: Toshiba raw (`n = 10`, 6.96% / 12.15%) | 20.5% (0.0%) | 8.8% | **5.7% (10.0%)** | **5.9%** |
| C: Toshiba cal2 (`n = 10`, 6.96% / 1.49%) | 22.7% (0.0%) | 7.5% | **6.3% (0.0%)** | **6.5%** |

### Numerator and denominator

HAA% is V_HAA divided by V_lung. On a log scale, its change splits into two parts: Δlog HAA% = Δlog V_HAA - Δlog V_lung. The table shows how much of the variance each part carries.

| Group and band (raw HU) | Share of variance: numerator / denominator | Shapley share of the denominator | Slope of Δlog V_band on Δlog V_lung (`r`) |
|---|---:|---:|---:|
| A_hi `\|ΔV\|>10%` (`n = 25`), HAA | **51.0% / 49.0%** | 49.6% | -0.95 (`r = -0.91`) |
| B `breath_submax` (`n = 20`), HAA | **58.8% / 41.2%** | 42.4% | -1.36 (`r = -0.96`) |
| AB swing (`n = 45`), HAA (`-600..-250`) | **56.5% / 43.5%** | 44.8% | -1.21 (`r = -0.94`) |
| AB swing (`n = 45`), Dense (`-500..-100`) | **53.4% / 46.6%** | 46.8% | -1.05 (`r = -0.93`) |
| AB swing (`n = 45`), Broad (`-700..-250`) | **57.0% / 43.0%** | 44.9% | -1.24 (`r = -0.94`) |
| D RIDER same-day (`n = 16`), HAA | **41.5% / 58.5%** | 55.7% | -0.38 (`r = -0.49`) |

Going from the deeper breath to the shallower one in the pooled swing group (n = 45), the median pair has -14.2% lung volume, **+20.4%** V_HAA and **+44.2%** HAA%. With HU calibration the numerator share stays at **55.8%** (one-point) and **56.0%** (two-point). So the effect comes from tissue being squeezed across fixed HU cut-offs, and not from the HU scale.

### Toshiba raw image audit (10 pairs)

The median HU of outside air in the image corners is **-1030.5**, and a median of 55.8% of corner voxels lie below -1025 HU. The raw trachea median is **-1015.5 HU**. After eroding the trachea mask in 3D it is **-1028.0 HU**, and its change follows the change in corner air (r = +0.790). Erosion removes +12.5 HU of bias from the trachea wall. The two-point fix with the eroded trachea and the aorta brings mass rSD from **12.15%** to **1.49%**. In one pair (`C_064`) the mass change goes from +50.8% to +5.5%.

![Raw image check](../voxel_study/voxel_validation_figure.png)

## 3. CT-FM breath pilot (mixed result)

- **Model:** `project-lighter/ct_fm_feature_extractor` (Apache-2.0, `SegResEncoder`, 77.76M parameters). The weights load with 0 missing and 0 unexpected keys. The input is a 128^3 body crop in SPL orientation at isotropic spacing (median 2.656 mm).
- **Splits by patient** (non-Toshiba, same scanner, same slice thickness; 200 patients, 400 scans):
  - `train_bo`: 70 pairs, plus 140 synthetic mass-preserving warps (mean |ΔV_sim| = 14.44%, mean |ΔM_sim| = 0.72%)
  - `val_bo`: 15 pairs, used for tuning only
  - `test_bo`: 15 pairs
  - `test_bflag`: 20 pairs with a flagged weak breath
  - `test_all35`: `test_bo` and `test_bflag` together
  - `eval_fib_pos` and `eval_neg`: 40 patients each

The seven models:

- **M0a** is the frozen CT-FM embedding as it comes.
- **M0b** is the same embedding, standardised on `train_bo`. It is the reference.
- **M1** is a residual MLP that only pulls the two scans of a pair together. It is a control that is allowed to collapse.
- **M2** is a residual MLP trained only on the 140 synthetic warps.
- **M3** is a residual MLP trained only on the 70 real mass-picked pairs. It is the mean of 3 seeds.
- **M4a** is a linear step that removes the mean breath direction.
- **M4b** is a linear step that removes the first PCA direction of the pair differences (k = 1, chosen on `val_bo`).

How to read the columns:

- **L2:** the mean distance between the two scans of a pair, divided by the mean distance between different patients. Lower means the pair sits closer together. `eval_hi` holds the pairs from the 80 evaluation patients with |ΔV| > 10%, and `eval_lo` those with |ΔV| < 5%.
- **`dvol` Ridge r:** a Ridge probe is trained on `train_bo` to predict the volume change from the difference between the two embeddings. This is its Pearson r on `test_all35`. Near zero means the breath can no longer be read out.
- **AUROC:** a linear probe for the fibrosis flag (`fib61`) or the emphysema flag (`emp59_any`). Mean uses both scans. Scan 1 uses the first scan only.
- **Flip:** among pairs with |ΔV| > 10%, the share where the predicted `fib61` label differs between the two scans.
- **Re-ID top-1:** how often the nearest first scan to a second scan belongs to the same patient, on the 35 test pairs.

| Model | L2 `test_bo` | L2 `test_bflag` | L2 `test_all35` | L2 `eval_hi` / `eval_lo` | `dvol` Ridge r | `fib61` AUROC, mean | `fib61` AUROC, scan 1 | `emp59_any` AUROC | `fib61` flip | Re-ID top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0a: frozen, raw | 0.597 | 0.615 | 0.607 | 0.569 / 0.648 | +0.670 | 0.731 | 0.673 | 0.686 | 47.5% | 42.9% |
| M0b: frozen, standardised (reference) | 0.630 | 0.660 | 0.647 | 0.598 / 0.672 | +0.537 | 0.731 | 0.673 | 0.686 | 47.5% | 42.9% |
| M1: naive alignment (control) | 0.522 | 0.525 | 0.524 | 0.474 / 0.525 | -0.058 | 0.688 | 0.591 | 0.685 | 37.5% | 44.8% |
| M2: synthetic warps | 0.553 | 0.632 | 0.598 | 0.512 / 0.570 | +0.633 | 0.724 | **0.683** | 0.682 | 35.8% | 43.8% |
| M3: mass-picked pairs (3 seeds) | 0.568 | **0.580** | **0.575** | 0.533 / 0.586 | **+0.070** | 0.683 | 0.580 | **0.701** | **34.2%** | 44.8% |
| M4a: linear, mean direction removed | 0.634 | 0.658 | 0.648 | 0.600 / 0.687 | -0.306 | **0.738** | 0.664 | 0.663 | 35.0% | 42.9% |
| M4b: linear, first PCA direction removed | 0.644 | 0.686 | 0.668 | 0.622 / 0.671 | +0.558 | **0.747** | 0.643 | 0.687 | 45.0% | 48.6% |

### What the results say

- **Mass-picked pairs teach the breath direction. Synthetic warps do not.** After M3, the Ridge probe can no longer read the volume change on the 35 test pairs (r = +0.070, down from +0.537). After training on synthetic warps (M2) it still can (r = +0.633).
- **Paired bootstraps, M3 against M0b (1,000 draws).** On `test_all35` the L2 change is -0.069 (p < 0.001). On `test_bo` it is -0.053 (p = 0.014). On `test_bflag` it is -0.083 (p = 0.010). On `eval_hi` it is -0.067 (p < 0.001). Single-scan `fib61` AUROC drops by 0.092 (95% CI -0.174 to -0.020, p = 0.020). With the mean of both scans the drop is 0.042 (p = 0.114).
- **Why there is a trade-off.** The breath direction is a small part of what changes in a year. On `test_all35`, only 7.6% of the squared change in the frozen embedding lies along the mean breath direction of the training pairs (`u_ref_energy_frac_t35` for M0b in the results file). The rest is everything else that differs between two scans. An adapter that pulls whole pairs together removes some of that too, and some of it carries disease signal.
- **Leads for later.** Frozen `s4` features (256-d) beat `s5` on `emphysema59_any` (0.742 against 0.686). Linear PCA with k = 8 lifts Re-ID from 42.9% to 65.7%, with a `dvol` Ridge r of -0.031 and a `fib61` mean AUROC of 0.716.

All metrics are in [ml_results.json](../ctfm_ml/ml_results.json).

![CT-FM breath pilot](../ctfm_ml/ctfm_breath_invariance.png)

## 4. The command line tool

[lung_mass_diagnostic.py](../lung_mass_diagnostic.py) takes any CSV with one row per scan and the columns `patient_id`, `visit_date`, `fibrosis_pct`, `lung_vol_ml` and `mean_hu`. Optional columns are `trachea_median_hu`, `trachea_p10_hu`, `aorta_median_hu`, `mfr`, `kernel`, `fvc_ml` and `arm`.

It checks for air HU drift, applies the one-point or two-point fix if asked, and compares how repeatable the fibrosis score is per litre and per gram. It also checks the regression slope against -F0 * Δlog(V), checks the link with FVC, and gives sample size ratios per arm.

The answer is one of four labels: `USE_MASS_NORMALIZATION`, `NO_VOLUME_ARTIFACT`, `CALIBRATE_HU_FIRST` or `INCONCLUSIVE`. Seven unit tests in [test_lung_mass_diagnostic.py](../test_lung_mass_diagnostic.py) cover it.

## 5. Limits

- NLST code 61 in `nlst_ctab` mixes reticulation, honeycombing, fibrosis and focal scar. There are no pixel-level fibrosis labels. The HAA bands are stand-ins based on attenuation.
- Mass is conserved when the tissue stays the same and only the breath changes. In acute oedema, pneumonitis or alveolar inflammation, fluid adds real lung mass. There a change in mass is signal and not noise.
- The CT-FM pilot uses 70 yearly training pairs and one global-pooled 512-d embedding. Lung-masked pooling over several scales (`s4` and `s5`) and removing a rank-k subspace are the baselines to try before any larger fine-tuning run.
- The Toshiba raw image audit has 10 pairs. Use 16.46% to 5.11% (n = 2,431) as the cohort estimate and 12.15% to 1.49% (n = 10) as a raw image confirmation.
