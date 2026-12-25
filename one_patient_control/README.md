# The one-patient control

Everyone who builds a foundation model for CT says how many scans it saw. I wanted to ask a smaller question. What does the same training learn from one patient?

So I trained a small 3D model from scratch, many times over. Sometimes it learned from the scans of 256 people. Sometimes it learned from the scan of one person. The time, the number of image cubes, the settings and the starting weights stayed the same. Then I froze each model and gave it people it had never seen. It had to find each person's own scan from a later visit.

The short answer: one patient got the model most of the way, and training longer helped more than adding patients did. But one patient was not enough. I had written down a pass mark before the exam, and the test in Istanbul missed it by 0.2 points. Three later experiments leaned the same way there.

![How often each model finds the same person again, and what more patients and more training added](one_patient_control.png)

## What I found

### 1. One patient went a long way, and still missed the mark

| Trained on | US, 248 people, one year later | Istanbul, 255 people, 90 days later or more |
| --- | --- | --- |
| Nothing. Random weights | 57% | 35% |
| Made-up scans, no patient | 76% | 47% |
| **1 patient** | **86%** | **59%** |
| 4 patients | 87% | 58% |
| 16 patients | 86% | 60% |
| **256 patients** | **87%** | **61%** |
| No model. A tiny thumbnail of the scan | 66% | 44% |

Going from one patient to 256 added 1.0 points in the US group (95% interval minus 1.2 to 3.2) and 2.2 points in Istanbul (minus 0.8 to 5.2). The single patients were 6 different people in 6 separate runs. In the US group the worst of them reached 84% and the best 87%.

I also did it the other way round. I trained on scans from Istanbul and tested on the same Americans. One patient reached 86% and all 255 patients 87%. The gap was 1.5 points (minus 1.2 to 4.3).

Before the exam I had written down what would count as "one patient is enough". The whole interval had to stay below 5 points, every time. In the US group it does, with either set of training scans. In Istanbul it ends at 5.2. So the answer is no. I did not move the mark, and I did not add runs to get under it. Sixteen patients missed it in Istanbul too, at 5.6.

It was a narrow miss. The sentence I had ready for this case was "the number of patients made a difference". One exam alone cannot carry that sentence, because all of these intervals include zero as well. Part 4 is why I still think it is true in Istanbul.

### 2. Training longer helped more than adding patients

I had written this question down before the exam too. I took the 256-patient models early, after 800 steps, and gave them the same exam. They reached 79% in the US group and 51% in Istanbul. Training them 16 times longer added 7.7 points (4.1 to 11.4) and 9.7 points (5.8 to 13.3). That is more than the 256 patients added over one, by 6.7 points (3.4 to 10.1) and 7.5 points (3.6 to 11.1).

Then I let one run of each go on four times longer, to 51,200 steps. In the US group the two ended level, at 88.1% and 88.5%. In Istanbul the 256-patient model ended 3.7 points ahead.

### 3. The exam may not notice extra patients

A small gap can mean two things. Either the training did not use the extra patients, or the exam cannot see what they taught. To tell these apart, I kept the same encoder, the same people and the same number of cubes, and changed only the lesson. This time the model learned by comparing. Two views of the same place should look alike, and views of different places should not. I wrote this test down after I had seen the main result and before I ran it.

The gap stayed small. One patient reached 79% in the US group and 53% in Istanbul, 256 patients 81% and 55%. That is 2.0 points (minus 2.2 to 6.2) and 2.8 points (minus 1.7 to 7.5), with two runs each. So this test could not show that the exam notices how many patients a model has seen. It does notice how long a model has trained. The small gaps above may say as much about the exam as about the training.

### 4. In Istanbul, four experiments leaned towards more patients

I looked at this after I had seen the results, so read it as a hint. In Istanbul the 256-patient models came out ahead by 2.2 points in the main exam, 2.8 when the model learned by comparing, 3.7 after the longest training and 3.9 with a model three times larger. Together that is 3.2 points (0.7 to 5.6). Single runs can move by two or three points on their own, and the interval allows for that. In the US group the same four came to 0.9 points (minus 0.7 to 2.6).

All of these models learned from American scans. So my best guess is this. At home, one patient was about as good as 256. In another country, the extra patients helped a little. The other way round, trained in Istanbul and tested in the US, the gap was 1.5 points, so the guess is not a safe one.

### 5. Then I took away the last patient

One patient came close to 256. So I asked what happens with none.

Scanners are tested on plastic chests. They have ribs, a heart and vessels, and nobody inside. I trained the same model on one CT scan of such a chest, three times, and gave it the same exam. I wrote the pass mark down first: at least 5 points above the made-up scans.

| Trained on | US, 248 people | 381 more Americans |
| --- | --- | --- |
| Nothing. Random weights | 57% | 52% |
| No model. A simple measure of texture | 73% | 72% |
| Made-up scans, no patient | 76% | 74% |
| **One plastic chest** | **84%** | **83%** |
| 1 patient | 86% | |
| 256 patients | 87% | |

The second exam has more people to choose from, so it is harder. Compare within a column. It is empty for the patient models because they had trained on people from that group.

The plastic chest ended 2.9 points below 256 patients (95% interval 0.1 to 5.8). It was not the only odd teacher that worked. A small universe, made on the computer by letting gravity pull 17 million particles together, reached 84% and 80%. In single runs, two electron microscope scans did well too: a mouse hair root got 83%, and human airway cells grown in the lab got 82%. I tried ten odd teachers in all. Only two passed my rule in three fresh runs, the chest and the universe. Some did worse than the made-up scans. Trees grown on the computer got 69% in one run, so branching alone is not enough. I don't know what the good ones share.

I read this as a result about the exam. Finding the same person again takes very little medical knowledge. With no learning at all, a simple measure of texture already finds 73%. So this exam cannot say how many patients a model needs, and that includes my own one-patient result above.

It did not help with disease. I gave the frozen models 100 labelled people from Istanbul and asked for 18 findings from the radiology reports. The plastic chest did no better than a plain histogram of the scan.

So the use is as a check. Train your recipe once on a plastic chest and give it your exam. If it comes close to your real model, the exam says little about what your model learned from patients.

Limits: one small model, one kind of exam, and a recipe that was tuned on people. The plastic chest was designed by people who know anatomy, so "no patient data" is right and "no human knowledge" is not. Most of the code and the runs were done with Claude, an AI model. A second session recomputed the scores and ran the exam with the 381 people. The runs of this part are not in `results.json`.

Plastic chest: *Lung Phantom*, The Cancer Imaging Archive, CC BY 3.0. [doi:10.7937/K9/TCIA.2015.08A1IXOO](https://doi.org/10.7937/K9/TCIA.2015.08A1IXOO)

Mouse hair root and human airway cells: OpenOrganelle, Janelia Research Campus, CC BY 4.0. [doi:10.25378/janelia.23969052](https://doi.org/10.25378/janelia.23969052) and [doi:10.25378/janelia.25625346](https://doi.org/10.25378/janelia.25625346)

## How I tried to break it

- Maybe the model only recognises the scanner. So I let it choose only among people scanned on the same scanner model. With fewer people to choose from, every score goes up. One patient reached 93% in the US group and 65% in Istanbul, 256 patients 94% and 68%, and the thumbnail 80% and 52%.
- Maybe it never needed a real body. So I trained on scans that I made up on the computer, with CT-like values and no anatomy. That model reached 76% in the US group, against 57% with no training and 86% with one real patient. So part of what it learns has nothing to do with bodies. Most of the rest it finds in one body.
- Maybe the extra patients did teach it something. They did. The training hides parts of the scan and asks the model to fill them in. On new people, the one-patient models were 4% worse at this than the 256-patient models after 800 steps, 8% after 3,200 and 16% after 12,800. In the longest run it was 28% after 51,200. Sixteen patients were level with 256 at 12,800 steps. It hardly showed when the model had to find a person.
- Maybe a larger model would use the extra patients better. I repeated it with a model about three times larger, once with one patient and once with 256. One patient reached 88% in the US group and 58% in Istanbul, 256 patients 88% and 62%.
- Maybe my way of scoring decides the answer. I had fixed it before the exam. Afterwards I tried six others: 16, 32 or 128 components in place of 64, no whitening, plain distance, and the average features only. The gap between 256 patients and one moved between minus 3.0 and 4.7 points.
- Maybe the exam cannot tell a strong model from a weak one. So I gave it to CT-FM, a published model that learned from 148,000 scans. It found 73% of the people in the US group and 53% in Istanbul. That is not a ranking, because CT-FM was built for other work and the scoring matters for it. With 128 components it reaches 86% and 65%, and my 256-patient models 91% and 67%. So I do not know how high a better model could score here.
- Maybe another question tells more. I asked the frozen models for age and for 18 findings from the radiology reports, in 318 people from Istanbul. For age, R² was 0.57 with no training, 0.63 with one patient, 0.61 with 256 and 0.72 with CT-FM. For the findings, the average AUROC was 0.69 with one patient, 0.70 with 256 and 0.68 with a plain histogram of the scan. The histogram did about as well as any model, so the findings say little here.

## What was already known

People have asked this about photographs. In 2020 Asano and colleagues showed that a single image teaches the first few layers of a network as well as millions of images do. The deeper layers still need more ([Asano et al., 2020](https://arxiv.org/abs/1904.13132)). In 2021 El-Nouby and colleagues found that training by filling in hidden parts, which is what I do here, depends less on the size of the dataset than training by comparing images ([El-Nouby et al., 2021](https://arxiv.org/abs/2112.10740)). Very large models trained for a long time do gain from more images ([Xie et al., 2023](https://arxiv.org/abs/2206.04664)). And in October 2026 Barseghyan and colleagues showed that, for the same budget, fewer images seen more often can win on satellite and first-person images ([Barseghyan et al., 2026](https://arxiv.org/abs/2610.19013)).

In medical CT, GALA-3D reported in November 2026 that 25,414 scans gave better segmentation than models trained on far more ([Portafaix et al., 2026](https://arxiv.org/abs/2611.37515)).

I looked for this experiment on chest CT, counted in patients and going down to one, and did not find it. That does not prove that nobody has done it.

## Why this matters

More scans cost money, time and consent. Before asking for them, it helps to know whether the training can use them.

The control costs one extra run, on one patient. Give both models the exam you care about. If the one-patient run comes close to yours, the extra patients did little for that exam. More people may not help until something else changes: the model, the training time or the exam.

I think this matters most for rare lung diseases, where there are few people to ask. That is my reading of the result. I did not test it on a rare disease.

## How it was done

- Model: a 3D masked autoencoder with 5.4 million weights, written from scratch. It gets a cube of 64 x 64 x 64 voxels at 1.5 mm. Three quarters of the cube is hidden and the model has to fill it in. No pretrained weights anywhere.
- Training: 12,800 steps of 8 cubes, about four minutes on one Mac mini. The only thing that changes between arms is how many people the cubes come from. One person's scan is read about 3,800 times. With 256 people, each scan is read about 15 times.
- Exam: 32 cubes per scan, frozen model, no labels, no further training. For each person I take the most similar scan from the other visit. The score is how often it belongs to the same person, averaged over both directions.
- People: nobody is in both the training and the exam. The American scans come from the National Lung Screening Trial (NLST), the Istanbul scans from CT-RATE.
- Rules: I wrote down what would count as a yes before running the exam. It is in [PLAN.md](PLAN.md). That is a private note with the time from my own computer, not a public registration.
- Runs: every run of the exam is in [results.json](results.json), and none was dropped. Part 5 is the exception. Its runs are not in the file.
- Intervals: people and training runs are resampled together, 10,000 times.

## Limits

- The model is small and the training is short: 5.4 million weights and a few minutes. Published models train for days or weeks on far more scans. My result says nothing about them. The control is how you would find out.
- 256 people is the largest group I tried.
- The Istanbul exam was too small to tell a gap of 2 points from a gap of 5.
- My test of whether the exam notices extra patients could not show that it does. That is the weakest part of this work.
- Finding the same person again tests what the model sees. It is not a clinical task. The clinical part of my exam, the report findings, was too weak for every model to say much.
- The longer runs and the larger model were done once each, so they prove little on their own.
- Everyone in NLST was a current or former heavy smoker, and those scanners are from the early 2000s.
- This is research, not clinical advice. Do not use it for a patient.

## What's in here

| Path | What it is |
| --- | --- |
| `mae.py` | The model and the training loop |
| `train.py` | The arms: how many people, which people, how long |
| `compare.py` | The other lesson, learning by comparing |
| `artificial.py` | Makes the volumes that have CT-like values and no anatomy |
| `exam_people.py` | Puts the exam people in a folder of their own, away from the training pool |
| `features.py` | Turns a scan into one list of numbers with a frozen model |
| `rivals.py` | The simplest rivals, with no model at all |
| `recognise.py` | The main exam, and other ways to score it |
| `together.py` | The gap over several experiments at once |
| `read_labels.py` | The second exam: age, sex and report findings |
| `torch_encoder.py` | Reads the trained weights in PyTorch |
| `fetch_nlst.py`, `people_nlst.csv` | Downloads the public American scans that were used |
| `make_figure.py`, `results.json` | The figure and every number behind it |
| `PLAN.md` | What was fixed before the exam |
| `test_one_patient_control.py` | Eight quick tests |

## Run it yourself

You need a Mac with Apple silicon, because the training uses MLX. The tests need no downloads.

```bash
pip install -r requirements.txt
pytest
```

The scans are public. About 170 GB pass through in small batches and about 15 GB stay on disk.

```bash
python fetch_nlst.py people_nlst.csv DATA
python exam_people.py people_nlst.csv DATA EXAM
python train.py DATA RUNS --people people_nlst.csv --sizes 1,256 --seeds 0,1
mkdir FEATURES
python features.py untrained:0 FEATURES/untrained_0.npz 'EXAM/*.npy'
for n in 1 256; do for s in 0 1; do
  python features.py RUNS/patients_${n}_${s}_12800.safetensors FEATURES/patients_${n}_${s}_12800.npz 'EXAM/*.npy'
done; done
python recognise.py FEATURES --scanners people_nlst.csv --few 1
```

CT-RATE needs its own access request and is for non-commercial research only. Nothing made from it is in this folder except the scores.

## Credits

- NLST: National Lung Screening Trial Research Team. *Data from the National Lung Screening Trial (NLST)*. The Cancer Imaging Archive, 2013. [doi:10.7937/TCIA.HMQ8-J677](https://doi.org/10.7937/TCIA.HMQ8-J677)
- CT-RATE: Hamamci IE, et al. *Generalist foundation models from a multimodal dataset for 3D computed tomography*. Nature Biomedical Engineering, 2026. [doi:10.1038/s41551-025-01599-y](https://doi.org/10.1038/s41551-025-01599-y)
- NCI Imaging Data Commons: Fedorov A, et al. Cancer Research, 2021. [doi:10.1158/0008-5472.CAN-21-0950](https://doi.org/10.1158/0008-5472.CAN-21-0950)
- CT-FM: Pai S, et al. *Vision Foundation Models for Computed Tomography*, 2025. [doi:10.48550/arXiv.2501.09001](https://doi.org/10.48550/arXiv.2501.09001)
