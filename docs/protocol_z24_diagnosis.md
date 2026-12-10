# Protocol q1390: why spectral inputs score high on Z24, and one pre-specified transfer to CLMM-Net (q1390-z24-diagnosis-v1)

Status: written before any q1390 run. Code and results are pending. Complete input only; no sensor loss. Z24 only.

## Why

On Z24 under the EADP data partition, time-domain baselines score AUROC 0.67-0.75 and balanced accuracy 0.49-0.54, while spectral inputs score clearly higher (project notes: spectral PCA 0.90 under protocol v3.1). The reason is not yet known: it may be a real damage cue, or the separation of healthy setups. This protocol first diagnoses the cause on a development part of the data, then tests one named change on a separate confirmation part. Nothing is tuned on the confirmation part.

## Data (the partition of the EADP preprint, used here as a data split with citation)

Five reference channels R1V, R2V, R2L, R2T, R3V at 100 Hz, 60-second windows. Intact campaign 01: setups 1-4 fit (120 windows), setup 5 checkpoint (30), setups 6-7 threshold calibration (60), setups 8-9 healthy test (60). Damaged windows from campaigns 03-07 and 09-17; campaigns 02 and 08 are reported separately and excluded from binary metrics. Thresholds: 95th percentile of the calibration scores. (To be checked against `eadp_split.py` before any code is written; a mismatch is recorded as an amendment.)

**Development and confirmation parts, fixed here.**
- Development: damaged campaigns 03, 05, 07, 09, 11, 13, 15, 17 and healthy test setup 8.
- Confirmation: damaged campaigns 04, 06, 10, 12, 14, 16 and healthy test setup 9. Not scored until the transfer rule below is committed.
- Fit, checkpoint and calibration windows are shared by both parts.

## Representations (same detector, split, seed, budget and threshold rule across rungs)

- R0: time-domain input as in `baselines_eadp.py`.
- R1: uncentred log-Welch spectra with within-recording VMD (2 modes, alpha 150) and modal weights ("Without EADP" of the preprint).
- R2: R1 with each channel's log spectrum centred across frequency.
- R3: R2 plus power shares of the five reference bands (EADP itself). R3 is a diagnostic reference only and is not claimed as a contribution of this paper.
Spectral parameters follow Table 1 of the preprint (K = 120 bins on 2-35 Hz, five healthy PSD peaks with plus or minus 0.3 Hz, sequence length H = 16) and are not changed.

## Diagnostics (development part only; D1-D5 each reported with mean and sample SD over ten seeds)

- D1: AUROC, pAUC at FPR 0.05, balanced accuracy, recall, FPR for each rung and each detector of `baselines_eadp.py` (PCA-SPE, LSTM-AE, TranAD, TimesNet, ModernTCN, ScatterAD, CNN-AE), paired across rungs.
- D2: AUROC per damaged campaign, and its minimum.
- D3: healthy-separation test: AUROC of healthy test setup 8 against the calibration windows (setups 6-7), per rung. A rung that separates healthy setups is read with that caveat.
- D4: Spearman correlation of each score with window log energy.
- D5: contribution per channel and per frequency band (leave-one-channel-out and leave-one-band-out AUROC changes).

## Transfer to CLMM-Net (one change, named before the confirmation part is scored)

After D1-D5, the author names one change to the time-domain CLMM-Net pipeline that follows from the diagnosis (a pre-processing or an input channel that carries what the best rung carries). It is committed as Amendment 1 to this protocol with its exact definition before the confirmation part is scored.

Acceptance rule, fixed here: on the confirmation part, over ten paired seeds, the changed CLMM-Net must beat the unchanged CLMM-Net by at least 0.03 mean AUROC and 0.03 mean balanced accuracy, with the AUROC higher in at least 8 of 10 seeds. Otherwise it is not adopted and the result goes to NEGATIVE_RESULTS.md (EN and VI).

## Reporting

All rungs, detectors and parts are reported, including those that do not support the transfer. A configuration is not dropped after its result is seen. Z24 has five channels, so conclusions about spatial relations among many sensors are out of scope.
