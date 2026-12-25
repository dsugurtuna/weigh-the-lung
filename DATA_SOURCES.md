# Data sources, credits and licences

This repository holds code, tests and summary results only. It does not hold any scan images, patient names or model weights. Every input of the main study is public, needs no login, and can be downloaded with the scripts in `scripts/`. The side study in `one_patient_control/` has inputs of its own. They are listed below.

The MIT licence in [LICENSE](LICENSE) covers the code and the summary files in this repository. It does not cover the datasets or the model below. Each of those keeps its own licence, listed in the table.

## Inputs

| Asset | Source / Identifier | Licence | Local Destination (gitignored) | Fetch Script | Verification |
|---|---|---|---|---|---|
| TotalSegmentator v1.5.6 NLST PyRadiomics features | Zenodo record [13900142](https://zenodo.org/records/13900142) (concept [`10.5281/zenodo.8347011`](https://doi.org/10.5281/zenodo.8347011)), `pyradiomics_features_parquet.zip` (1,436,750,506 bytes) | CC BY 4.0 | `data/pyradiomics_features_parquet.zip` and 7 parquets in `data/lobes/` | `scripts/fetch_zenodo_pyradiomics.py` | MD5 `fce128321e6d6fbd6771e1a90d6891b6` |
| NCI IDC v26 `ct_index` and `clinical_index` | [`idc-index`](https://github.com/ImagingDataCommons/idc-index) `0.14.0` / `idc-index-data` `26.0.0` | CC BY 4.0 | `data/ct_index.parquet`, `data/clinical_index.parquet` | `scripts/fetch_idc_index.py` | Version-pinned release artifact |
| Open NLST clinical tables (`nlst_screen`, `nlst_ctab`, `nlst_ctabc`, `nlst_prsn`) | NCI IDC v26 clinical export (`s3://idc-open-metadata/bigquery_export/idc_v26_clinical/`) | CC BY 4.0 | `data/nlst_*.parquet` | `scripts/fetch_idc_index.py` | 99.99% patient-year match to TotalSegmentator |
| NLST raw CT and TotalSegmentator DICOM SEG | NCI Imaging Data Commons (`nlst` collection; streamed in bounded batches and deleted immediately) | CC BY 4.0 | Not persisted (`tmp_dicom/` deleted per batch) | `voxel_study/task2_voxel_cohorts.py`, `ctfm_ml/extract_ctfm_embeddings.py` | `max \|vol_err\| = 0.0569%`, `max \|hu_err\| = 0.00032 HU` |
| RIDER Lung CT (same-day repeat CT) | NCI Imaging Data Commons (`rider_lung_ct` collection; streamed and deleted immediately) | CC BY 4.0 | Not persisted (`tmp_dicom/` deleted per batch) | `voxel_study/task2_rider.py` | Matched kernel and slice thickness checked in headers |
| `CT-FM` feature extractor weights | Hugging Face [`project-lighter/ct_fm_feature_extractor`](https://huggingface.co/project-lighter/ct_fm_feature_extractor) (77.76M params, 311 MB `model.safetensors`) | Apache-2.0 | `ctfm_ml/weights/` | `scripts/fetch_ctfm_weights.py` | `missing_keys = 0`, `unexpected_keys = 0` |

## The one-patient control

None of these scans are stored here. The folder holds code, scores and a list of public NLST numbers.

| Data | What it was used for | Where it is | Licence |
|---|---|---|---|
| NLST | Training, and the American exam | [doi.org/10.7937/TCIA.HMQ8-J677](https://doi.org/10.7937/TCIA.HMQ8-J677) | CC BY 4.0 |
| CT-RATE | The Istanbul exam | [huggingface.co/datasets/ibrahimhamamci/CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) | CC BY-NC-SA 4.0. Non-commercial research only, access on request |
| Lung Phantom | The plastic chest | [doi.org/10.7937/K9/TCIA.2015.08A1IXOO](https://doi.org/10.7937/K9/TCIA.2015.08A1IXOO) | CC BY 3.0 |
| OpenOrganelle, `jrc_mus-guard-hair-follicle` | The mouse hair root | [doi.org/10.25378/janelia.23969052](https://doi.org/10.25378/janelia.23969052) | CC BY 4.0 |
| OpenOrganelle, `jrc_hum-airway-14953vc` | The human airway cells | [doi.org/10.25378/janelia.25625346](https://doi.org/10.25378/janelia.25625346) | CC BY 4.0 |

## Please cite

If you use or build on this work, please cite the datasets, tools and model it stands on:

- **NLST (CC BY 4.0):** National Lung Screening Trial Research Team. *Data from the National Lung Screening Trial (NLST)* [Data set]. The Cancer Imaging Archive (2013). `https://doi.org/10.7937/TCIA.HMQ8-J677`
- **RIDER Lung CT (CC BY 4.0):** Zhao B, Schwartz LH, Kris MG, Riely GJ. *Data From RIDER Lung CT* [Data set]. The Cancer Imaging Archive (2015). `https://doi.org/10.7937/K9/TCIA.2015.U1X8A5NR`. Associated publication: Zhao B, James LP, Moskowitz CS, et al. *Evaluating Variability in Tumor Measurements from Same-day Repeat CT Scans of Patients with Non-Small Cell Lung Cancer*. Radiology 252(1), 263-272 (2009). `https://doi.org/10.1148/radiol.2522081593`
- **TotalSegmentator segmentations and radiomics features on NCI IDC (CC BY 4.0):** Thiriveedhi VK, Krishnaswamy D, Clunie D, Fedorov A. *TotalSegmentator segmentations and radiomics features for NCI Imaging Data Commons CT images* [Data set]. Zenodo (2024). Concept DOI `https://doi.org/10.5281/zenodo.8347011`; record DOI `https://doi.org/10.5281/zenodo.13900142`
- **TotalSegmentator:** Wasserthal J, Breit H-C, Meyer MT, et al. *TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images*. Radiology: Artificial Intelligence 5(5), e230024 (2023). `https://doi.org/10.1148/ryai.230024`
- **NCI Imaging Data Commons (CC BY 4.0):** Fedorov A, Longabaugh WJR, Pot D, Clunie DA, Pieper S, Aerts HJWL, et al. *NCI Imaging Data Commons*. Cancer Research 81(16), 4188-4193 (2021). `https://doi.org/10.1158/0008-5472.CAN-21-0950`. Overview: Fedorov A, et al. *National Cancer Institute Imaging Data Commons: Toward Transparency, Reproducibility, and Scalability in Imaging Artificial Intelligence*. RadioGraphics 43(12), e230180 (2023). `https://doi.org/10.1148/rg.230180`
- **CT-FM (Apache-2.0):** Pai S, Hadzic I, Bontempi D, Bressem K, Kann BH, Fedorov A, Mak RH, Aerts HJWL, et al. *Vision Foundation Models for Computed Tomography*. arXiv:2501.09001 (2025). `https://doi.org/10.48550/arXiv.2501.09001`. Weights: `https://huggingface.co/project-lighter/ct_fm_feature_extractor`

## Privacy

No scan images, patient names or other personal health data are stored here. The CSV files under `voxel_study/data/` hold only the public, de-identified IDC and TCIA IDs and the numbers extracted from the scans. The two CSV files under `ctfm_ml/new_people_check/` hold numbers only, with no IDs.
