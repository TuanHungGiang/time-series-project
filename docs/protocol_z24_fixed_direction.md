# Protocol q1410: Z24 evaluation with fixed score direction and an explicit healthy-state shift (q1410-z24-fixed-direction-v1)

Status: written before any q1410 scoring. Stage A needs the saved score files of earlier runs; Stage B needs code that is not written yet. No result is claimed here.

## Why

A training-free probe on the 18-group Z24 protocol (`scripts/z24_energy_direction_probe.py`, 2026-12-11) found:
- All 12 healthy validation and test records have window energy far above the healthy fit distribution of their group (standardized z from 1.4 to 171; median 8.05 in validation and 16.8 in test), while the 252 damaged records sit near the fit distribution (median z 0.70 and 0.24).
- Energy with a fixed upper tail gives test AUROC 0.144; the label-chosen sign gives 0.856. The legacy runners choose the score sign of every model with labelled validation records, and the zero-reconstruction control of LSTM-AE and the energy control both reach about 0.86 only through that sign.
- The healthy evaluation records are the other healthy state of the same sensor group (state 01 or 08) than the training records, so a healthy-state shift, not damage, separates them from the fit data. There are only 6 healthy test records.

A ranking of detectors on this protocol therefore mixes damage detection, a label-chosen sign and a state shift. This protocol separates the three before any claim about CLMM-Net, TranAD or other baselines is made.

## Stage A: re-read saved scores (no retraining)

Inputs: `scores.csv.gz` and the sign file of earlier Z24 runs (the batch-60 run of 2026-12-10 and the baseline run behind the standard table). For every model and every mask condition:
1. Fixed-direction AUROC: the raw score with its documented upper tail (a larger score is more anomalous), with no label-chosen sign. This is the primary number.
2. Legacy AUROC: with the label-chosen sign, reported as a diagnostic and marked.
3. Direction agreement: whether the labelled sign equals +1. A model whose labelled sign is -1 is reported as inverted, and its legacy AUROC is not used to rank it.
4. Healthy-state shift: AUROC between the healthy test records and the fit-reference windows of the same group (0.5 means no shift), per model.
5. Damage versus the healthy test records, per damage state (state 03, 07, 09, 11, 12, 13, 15), with the number of records.

Reading rules, fixed here: a legacy AUROC above 0.5 with a fixed-direction AUROC below 0.5 is read as "healthy-state shift detected, not damage"; ranking claims use the fixed-direction AUROC only; no direction, state or group is selected on test records.

## Stage B: split without state shift (new training and scoring)

For each acquisition group, the 63 windows of 1,024 samples of each healthy training record (65,530 samples) are used in time blocks: windows 1-36 fit, 38-45 reference, 47-52 calibration, 54-63 within-state test (windows 37, 46 and 53 are dropped as gaps). Fit and reference are subsampled evenly to 8 windows each, as in the shared runner (`Z24_WINDOWS = 8`). Damaged and cross-state healthy records are unchanged. Records are scored by the median over windows, as before. Correction made after the first Kaggle attempt stopped before producing any score: the state-08 training records of setups 4-9 hold 64 windows (the other 12 records hold 63), so only windows 1-63 of each record are used and the 64th is dropped; no score or label informed this rule.

Evaluation sets:
- H_within: the within-state test windows (no state shift; optimistic because the session is the same, and said so).
- H_cross: the 6 healthy test records of the other state (state shift).
- Damage: the 126 damaged test records.

Primary endpoint: fixed-direction AUROC of damage against H_within. Secondary: against H_cross, and the alarm threshold from the calibration windows (Q90, record level) with recall and false-alarm rate on H_within and on H_cross separately. The gap between the two AUROCs is reported as the state-shift cost of each model.

Models: CLMM-Net (`clmm_paper` upper tail and, if accepted by q1400, the selected head), TimesNet, TranAD, ModernTCN, LSTM-AE, CNN-AE 1D, ScatterAD, PCA-SPE, and the zero-prediction energy control, with the shared batch 60, at most 50 epochs, patience 10, and seeds 20270906-20270915 (ten seeds; PCA-SPE and the energy control once). Nothing is tuned on any evaluation set.

## What counts as a finding

- A model is said to beat another on Z24 only if the paired seed difference of the fixed-direction AUROC on H_within is positive in at least 8 of 10 seeds and the mean difference exceeds 0.02; the same on H_cross is reported separately.
- If a detector's AUROC against H_cross falls below 0.5 while against H_within it exceeds 0.5, it is reported as state-shift sensitive; this is a result about the method, not a failure of the run.
- If the standard baseline table changes materially under fixed direction (any AUROC change above 0.05), the manuscript uses the fixed-direction numbers and states the legacy ones as a footnote.

## Out of scope

No change of the CLMM-Net architecture. Sensor-loss conditions are not run in Stage B. The R2 spectral transfer of q1390 and the q1400 head are evaluated with this protocol only after their own runs finish.
