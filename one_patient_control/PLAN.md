# What was fixed before the exam

Written on 24 December 2026 at 04:09 London time, before any model was tried on the exam people. The time and the hash come from my own computer, so this is a note to myself and not a public registration. The original is in Turkish (SHA-256 `8142c06cf3375ce3eda77dd650976322306fcca5c4c0fe9fe21013b5e2c2fcbd`). This is a translation of the parts that decide the answer.

**Question.** Same recipe, same training time, one patient's CT instead of 256 patients. Is anything lost?

**Arms.**
- A, NLST, pool of 256 people: 1 patient (6 runs, 6 different patients), 4 patients (3 runs), 16 patients (3 runs), 256 patients (4 runs).
- B, CT-RATE, pool of up to 256 people: 1 patient (4 runs) and the whole pool (3 runs).
- Same steps, same number of cubes, same settings and same starting weights in every arm. The decision is made at 12,800 steps.

**Main exam.** Find the same person's later scan. Top-1, averaged over both directions, 64 whitened components.
- T1: NLST, one year apart, people outside the pool.
- T2: CT-RATE, at least 90 days apart. Only for arm A, because arm B trains on these people.

**The exam is valid only if** the 256-patient model beats the untrained model by at least 10 points, with an interval above zero, and also beats the simplest rival, a 16 x 16 x 16 thumbnail.

**One patient is enough if** the upper end of the 95% interval for "256 patients minus 1 patient" is below 5 points, on T1 and on T2 in arm A.

**It repeats if** both conditions also hold in arm B on T1.

**Sentences chosen in advance.**
- All three hold: one patient taught as much as 256 patients in the same time.
- One patient fails but 16 pass: one patient was not enough, 16 were. This does not count as success.
- 16 also fail: the number of patients made a difference, and the size of the difference is reported.

**Reported whatever happens, without changing the verdict.** Reading age and 18 report findings. Training time against number of patients. The error on hidden voxels.

**Attempts to break it.**
1. Recognition only among people scanned on the same scanner model.
2. The simplest rivals: thumbnail, HU histogram, five numbers, untrained network.
3. Zero patients: the same training on artificial volumes without anatomy.
4. Four times longer training.
5. A model about three times larger.
6. A published model, CT-FM, on the same exams.

## A second note, written after the main result

Written at 06:16 on the same day, when I already knew that the main exam had missed its mark. It does not change that answer. None of the models below had been trained yet. I had only timed the code, with 2 people and 100 steps.

**Question.** Can this exam see patients at all? If it cannot, a small gap says nothing.

**Test.** Same encoder, same pool of 256 people, same number of cubes (1,600 steps of 64). Only the lesson changes, from filling in hidden parts to comparing two views of one place. 1 patient and 256 patients, two runs each. Same exams and same scoring.

**The test is valid only if** the 256-patient model beats the untrained model by at least 10 points.

**The exam can see patients if** the lower end of the 95% interval for "256 patients minus 1 patient" is above zero, on T1 and on T2. If it holds on one of them only, I say so.

**If there is no gap,** I have to write that I could not show that the exam sees patient variety.
