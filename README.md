# Weigh the Lung

[![tests](https://github.com/dsugurtuna/weigh-the-lung/actions/workflows/tests.yml/badge.svg)](https://github.com/dsugurtuna/weigh-the-lung/actions/workflows/tests.yml)

Scan the same person twice, a year apart. On the second scan the lungs look 10% smaller. Did the lungs change, or did the person just take a smaller breath?

I looked at 39,330 pairs of yearly chest CT scans from 22,111 people in a public lung screening trial. Every scan came with two numbers: how much space the lungs took up (volume) and how much the lung tissue weighed (mass). I wanted to know which of the two stays put when only the breath changes.

The short answer: lung volume moves with every breath. Lung mass mostly stays where it was. So weigh the lung before you believe a change.

![Lung volume changes by more than 10% far more often than lung mass](headline_volume_vs_mass.png)

## What I found

### 1. Volume swings. Mass holds.

I started with the cleanest group: 26,962 pairs where both scans came from the same scanner model (GE, Siemens or Philips). From one year to the next, the typical change in lung volume was 7.2%. For lung mass it was 4.0%.

The gap is wider for big changes. Volume moved by more than 10% in 24.6% of the pairs. Mass did that in 4.4%.

When the scanner model changed between the two scans (9,937 pairs), mass was less steady. It moved by more than 10% in 11.5% of them. Volume did in 28.0%.

### 2. A weak breath shows it best

In 251 pairs, the trial readers had marked one of the two scans as a weak breath hold. Here the typical change in volume was 22.0%. Mass changed by 5.3%.

It works because less air packs the tissue tighter. In these pairs, lungs that were 10% smaller were about 11% denser (slope -1.02). The two cancel out, and the weight stays the same.

### 3. It holds where readers saw scarring

In 4,175 pairs the readers had noted scarring on both scans. Volume changed by 6.5% and mass by 3.8%. Volume moved by more than 10% in 20.6% of these pairs. Mass did in 4.2%.

### 4. One scanner family breaks the rule, and there is a fix

On Toshiba Aquilion scanners (2,431 pairs) mass did worse than volume: 16.5% against 6.4%. More than half of these pairs (52.9%) showed a mass change above 10%.

The cause is the number the scanner gives to plain air. CT measures density in HU, where air is -1000 and water is 0. On these scanners the air value drifts from one scan to the next. Mass is worked out from HU, so mass drifts with it. The change in the air value inside the windpipe followed the change in mass closely (r = 0.88).

The fix uses two spots in the body that should read the same on every scan: air in the windpipe (-1000 HU) and blood in the aorta (+40 HU). I rescaled each scan so that both spots land on those values. After that, the typical mass change on Toshiba fell to 5.1%. The share of pairs above 10% fell to 8.1%.

Then I checked the fix on the raw images of 10 Toshiba pairs. The typical mass change went from 12.1% to 1.5%. Ten pairs is a small check, so I treat it as a confirmation and not as the main number.

The fix is only needed where the air value drifts. Applied to the Toshiba scans alone, it brings the share of big mass changes across all 39,330 pairs down from 9.2% to 6.4%. The other scanners stay as they were.

![Volume against mass across the trial, and the air drift on Toshiba scanners](nlst_mass_vs_volume.png)

Panel D uses 26,946 of the 26,962 pairs. The other 16 had no windpipe measurement in at least one scan.

Panels B and D show a simpler fix that uses the windpipe alone. It gets to 5.7%. The 5.1% above uses both spots.

### 5. The raw images say the same

Everything above comes from tables of measurements. To be sure, I went back to the images themselves for 172 scans. 140 came from the trial. The other 32 came from RIDER Lung CT: 16 people, each scanned twice on the same day.

In each scan I measured how much of the lung looks dense (between -600 and -250 HU). This is often used as a rough stand-in for scarring. Counted as a share of lung volume, it jumps when the breath changes. Counted per gram of lung, it is much steadier.

| Group | Typical change, as a share of lung volume | Typical change, per gram of lung |
| --- | --- | --- |
| 40 pairs with scarring noted on both scans | 31.5% | 16.2% |
| 20 pairs with one weak breath | 63.0% | 41.0% |
| 16 people scanned twice on the same day | 9.5% | 4.1% |

Plain millilitres of dense tissue, divided by nothing, were about as steady: 17.9%, 37.2% and 5.6%. So most of the gain comes from not dividing by lung volume, and little from dividing by mass.

### 6. Dividing by mass fixes only about half of it

A smaller breath does two things at once. The lung gets smaller. And the tissue gets packed tighter, so more of it crosses the line into "dense". Dividing by mass takes care of the first. It does nothing about the second.

I split the two in 45 pairs with a big breath change. 43.5% of the swing in the dense share came from the lung getting smaller. The other 56.5% came from more tissue counting as dense. Going from the deeper breath to the shallower one, the median pair had 14.2% less lung volume, 20.4% more dense volume and a 44.2% higher dense share.

So per gram is better than per litre. It is not a cure.

![Raw image check, the two-point fix and the split between the two effects](voxel_study/voxel_validation_figure.png)

### 7. Teaching an AI model to ignore the breath did not work

Last, I tried to make an AI model blind to breath depth. I used CT-FM, a public model that turns a CT scan into a list of 512 numbers. From the trial I picked pairs where volume changed by more than 10% and mass by less than 3%. In those pairs, the breath is the main thing that differs. I trained a small add-on with 70 of them, so that the two scans of a pair end up close together.

My first check said it worked. I trained a simple probe to read the volume change from the model's numbers, and tried it on 35 people it had not seen. Without the add-on it could (r = 0.54). With the add-on it could not (r = 0.07).

But that check was too easy. The probe had learned from the same 70 pairs that the add-on was trained to pull together. So I ran a harder one, and wrote down the pass mark first. I took 60 new people and let a new probe learn from them. To pass, r had to fall by half and end below 0.25. It went from 0.61 to 0.52. The breath was still there.

![With the add-on, a new probe still reads the change in lung volume](ctfm_ml/new_people_check/breath_still_readable.png)

The first check also showed a cost: the model got worse at spotting the scarring flag from a single scan. That score fell from 0.673 to 0.580 (AUROC, 80 people, p = 0.020). In 100 new people it fell from 0.641 to 0.612, which is small enough to be chance.

So the add-on did not do its job, and I am leaving it there. The lesson I took: to test whether something is gone, use new people and a new probe.

### 8. A side study: how many patients does a model need?

I trained the same small 3D model on 256 people, on one person, and on a CT scan of a plastic chest with nobody inside. Then it had to find each person again in a later scan. It got 87%, 86% and 84%. So that exam says little about how many patients a model needs. The whole story is in [`one_patient_control/`](one_patient_control/README.md).

## What was already known

Correcting lung CT numbers for breath depth is not a new idea. In emphysema research, Stoel and colleagues showed in 2008 that correcting lung density for lung volume cuts the noise in follow-up scans by half ([Stoel et al., 2008](https://doi.org/10.1513/pats.200804-040QC)). The "dry sponge" model goes one step further. It assumes that lung mass stays the same while volume changes. Staring and colleagues tested it in 2014 next to methods that do not need that assumption, and reported that the assumption is not valid ([Staring et al., 2014](https://doi.org/10.1118/1.4851535)).

My numbers fit both. Mass is much steadier than volume, but it is not constant. It still moves by about 4% from year to year.

What this repo adds is an open check at scale: tens of thousands of public scan pairs, a scanner problem with a fix, a look at the raw images, and code that anyone can run. It follows from my earlier study, [rider-airway-audit](https://github.com/dsugurtuna/rider-airway-audit), where dividing airway numbers by lung volume roughly halved the breathing noise.

## Why this matters

Lung scarring on CT is often reported as a share of lung volume. If a person breathes in less for the follow-up scan, that share goes up. On paper the disease got worse. Nothing changed in the patient.

Three habits help:

- Report lung mass next to lung volume. If volume moved and mass did not, suspect the breath.
- Check the air value in the windpipe before you trust mass. If it is far from -1000 HU, fix the HU scale first.
- Report dense tissue in millilitres or per gram of lung, not as a share of lung volume. Either way, this removes only about half of the breath effect.

## How it was done

- Data: chest CT scans from the National Lung Screening Trial (NLST), through the NCI Imaging Data Commons. The lung measurements come from public TotalSegmentator tables for these scans, so I did not have to outline 125,936 scans myself.
- Pairs: one scan per person per year. I kept pairs from two years in a row that were 270 to 460 days apart and used the same image filter. Pairs with a scan that the readers marked as inadequate were dropped. That left 39,330 pairs from 22,111 people.
- Mass: volume times density. Density comes from the average HU of the lung: (HU + 1000) / 1000 grams per millilitre. Air counts as 0 and water as 1.
- Typical change: a robust spread of the percent change between the two scans (1.4826 times the median absolute deviation). A few odd scans cannot pull it around.
- Raw images: I read the voxels inside the lung outlines and counted those between -600 and -250 HU. The outlines come from TotalSegmentator for the trial scans and from a simple threshold rule for RIDER.
- AI model: CT-FM, used as it is, with no fine tuning. The first check used 400 scans from 200 people, split so that nobody is in both the training and the test set. The harder check used 320 scans from 160 new people.
- Computer: one Apple silicon Mac.

## Limits

- One trial. Everyone in it was a current or former heavy smoker, and the scanners are from the early 2000s.
- The scarring flag in the trial (code 61) mixes reticulation, honeycombing, fibrosis and scars. Nobody outlined the scarred areas. The dense tissue measure is a stand-in based on HU and not a diagnosis.
- Mass only stays the same when the tissue stays the same. Fluid or inflammation adds real mass. In that case a change in mass is a signal and not noise.
- The AI model test is small: 70 training pairs, 60 new people for the breath, 100 for the scarring flag, one model and one way of summing up a scan.
- The raw image check on Toshiba has 10 pairs. Use 16.5% to 5.1% (2,431 pairs) as the estimate and 12.1% to 1.5% as a confirmation.
- This is research, not clinical advice. Do not use it for a patient.

## What's in here

| Path | What it is |
| --- | --- |
| `analyze_nlst_mass.py` | Builds the scan pairs and compares volume with mass |
| `analysis_summary.json` | Every number from that analysis |
| `make_figure.py` | Draws the four-panel trial figure |
| `make_headline_figure.py` | Draws the figure at the top of this page |
| `lung_mass_diagnostic.py` | A command line tool that runs the same checks on your own table |
| `test_lung_mass_diagnostic.py` | Seven tests for the tool |
| `test_voxel_reproduction.py` | Reruns the raw image analysis and compares it with the saved result |
| `test_new_people_check.py` | Recomputes the harder AI model check and compares it with this page |
| `voxel_study/` | The HU fix, the raw image checks and their result tables |
| `ctfm_ml/` | The AI model test and its results |
| `ctfm_ml/new_people_check/` | The harder check: the probes' guesses for the new people, and a script that recomputes the numbers |
| `one_patient_control/` | A small 3D model trained from scratch on 1, 4, 16 or 256 patients, and what the extra patients added |
| `scripts/` | Download scripts for the public inputs |
| `docs/TECHNICAL_REPORT.md` | Full methods and every table |
| `DATA_SOURCES.md` | Where the data comes from and how to credit it |

## Run it yourself

The tests need no downloads. You need Python 3.12 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-test.txt
pytest
```

That runs eleven tests. Seven check the command line tool on made-up cohorts. One reruns the raw image analysis from the saved tables and checks that it gives the same numbers. The other three recompute the harder AI model check from section 7 and compare it with the numbers on this page. On a Mac with MLX installed, eight more check the one-patient control.

To see all the numbers of that check and redraw its figure:

```bash
python ctfm_ml/new_people_check/recompute.py
```

To try the tool on your own data, make a CSV with one row per scan and these columns: `patient_id`, `visit_date`, `fibrosis_pct`, `lung_vol_ml`, `mean_hu`. These are optional: `trachea_median_hu`, `trachea_p10_hu`, `aorta_median_hu`, `mfr`, `kernel`, `fvc_ml`, `arm`.

```bash
python lung_mass_diagnostic.py --input cohort.csv --calibrate auto --output-json report.json
```

It answers with one of four labels: `USE_MASS_NORMALIZATION`, `NO_VOLUME_ARTIFACT`, `CALIBRATE_HU_FIRST` or `INCONCLUSIVE`.

To rerun the whole study, install the full set of packages and fetch the public inputs. The measurement tables are about 1.4 GB.

```bash
pip install -r requirements.txt
python scripts/fetch_zenodo_pyradiomics.py
python scripts/fetch_idc_index.py
python analyze_nlst_mass.py
python make_figure.py
python make_headline_figure.py
```

The raw image steps download scans in small batches and delete them again:

```bash
python voxel_study/task1_hu_calibration.py
python voxel_study/task2_voxel_cohorts.py
python voxel_study/task2_rider.py
python voxel_study/analyze_and_plot.py
```

The AI model steps:

```bash
python scripts/fetch_ctfm_weights.py
python ctfm_ml/extract_ctfm_embeddings.py
python ctfm_ml/train_and_eval_adapters.py
python ctfm_ml/make_figure.py
```

One thing to know: `voxel_study/analyze_and_plot.py` rewrites three files in place (`voxel_summary.json`, `data/voxel_metrics_all.csv` and the figure). On another computer the last digits can differ, so git will show them as changed. The results are the same.

## Credits

- NLST: National Lung Screening Trial Research Team. *Data from the National Lung Screening Trial (NLST)*. The Cancer Imaging Archive, 2013. [doi:10.7937/TCIA.HMQ8-J677](https://doi.org/10.7937/TCIA.HMQ8-J677)
- RIDER Lung CT: Zhao B, Schwartz LH, Kris MG, Riely GJ. *Data From RIDER Lung CT*. The Cancer Imaging Archive, 2015. [doi:10.7937/K9/TCIA.2015.U1X8A5NR](https://doi.org/10.7937/K9/TCIA.2015.U1X8A5NR)
- TotalSegmentator tables for NLST: Thiriveedhi VK, Krishnaswamy D, Clunie D, Fedorov A. Zenodo, 2024. [doi:10.5281/zenodo.13900142](https://doi.org/10.5281/zenodo.13900142)
- TotalSegmentator: Wasserthal J, et al. Radiology: Artificial Intelligence, 2023. [doi:10.1148/ryai.230024](https://doi.org/10.1148/ryai.230024)
- NCI Imaging Data Commons: Fedorov A, et al. Cancer Research, 2021. [doi:10.1158/0008-5472.CAN-21-0950](https://doi.org/10.1158/0008-5472.CAN-21-0950)
- CT-FM: Pai S, et al. *Vision Foundation Models for Computed Tomography*, 2025. [doi:10.48550/arXiv.2501.09001](https://doi.org/10.48550/arXiv.2501.09001)
- Stoel BC, et al. Proceedings of the American Thoracic Society, 2008. [doi:10.1513/pats.200804-040QC](https://doi.org/10.1513/pats.200804-040QC)
- Staring M, et al. Medical Physics, 2014. [doi:10.1118/1.4851535](https://doi.org/10.1118/1.4851535)

Full citations are in [DATA_SOURCES.md](DATA_SOURCES.md). To cite this work, use GitHub's "Cite this repository" button.

The code is MIT licensed. The data and the model keep their own licences, listed in [DATA_SOURCES.md](DATA_SOURCES.md). No scan images are stored here.
