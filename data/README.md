# Input Data (Not Redistributed)

This directory stores downloaded third-party inputs that are excluded from git via `.gitignore`. No raw DICOM images or patient-identifiable data are stored in this repository. See [`DATA_SOURCES.md`](../DATA_SOURCES.md) for full attributions and licences.

| Expected file(s) | Size | Source | Licence |
|---|---:|---|---|
| `pyradiomics_features_parquet.zip` | 1.44 GB | Zenodo record 13900142 (Thiriveedhi et al., 2024) | CC BY 4.0 |
| `lobes/pyradiomics_features_parquet/*.parquet` | 7 files | Extracted from the ZIP above (5 lung lobes, Trachea, Aorta) | CC BY 4.0 |
| `ct_index.parquet`, `clinical_index.parquet` | 6.2 MB / 178 KB | NCI IDC v26 release artifacts (`idc-index-data` 26.0.0) | CC BY 4.0 |
| `nlst_screen.parquet`, `nlst_ctab.parquet`, `nlst_ctabc.parquet`, `nlst_prsn.parquet` | ~2.1 MB | NLST clinical tables mirrored by IDC v26 | CC BY 4.0 |
| `nlst_same_kernel_pairs.parquet` | ~8.8 MB | Derived by `analyze_nlst_mass.py` from the inputs above | Derived (CC BY 4.0 inputs) |

## Download

```bash
python scripts/fetch_zenodo_pyradiomics.py
python scripts/fetch_idc_index.py
```
