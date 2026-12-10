# Protocol q1390: why spectral inputs score high on Z24, and one pre-specified transfer to CLMM-Net (q1390-z24-diagnosis-v1)

Status: written before any q1390 run. Code and results are pending. Complete input only; no sensor loss. Z24 only.

## Why

On Z24 under the EADP data partition, time-domain baselines score AUROC 0.67-0.75 and balanced accuracy 0.49-0.54, while spectral inputs score clearly higher (project notes: spectral PCA 0.90 under protocol v3.1). The reason is not yet known: it may be a real damage cue, or the separation of healthy setups. This protocol first diagnoses the cause on a development part of the data, then tests one named change on a separate confirmation part. Nothing is tuned on the confirmation part.

## Data (the partition of the EADP preprint, used here as a data split with citation)

Five reference channels R1V, R2V, R2L, R2T, R3V at 100 Hz, ambient (AVT) records only. A window is 1,024 samples (about 10.2 s); the first 60 non-overlapping windows of each record are used. Intact campaign 01 by setup: setups 1-4 fit, setup 5 checkpoint, setups 6-7 threshold calibration, setups 8-9 healthy test. Damaged windows from campaigns 03-07 and 09-17 (all setups); campaign 08 is reported separately and excluded from binary metrics (campaign 02 is not in the partition of `eadp_split.py`). Threshold: 95th percentile (`higher` interpolation) of the calibration scores. This section was checked against `eadp_split.py` (Amendment 1 below).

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

After D1-D5, the author names one change to the time-domain CLMM-Net pipeline that follows from the diagnosis (a pre-processing or an input channel that carries what the best rung carries). It is committed as Amendment 2 to this protocol with its exact definition before the confirmation part is scored.

Acceptance rule, fixed here: on the confirmation part, over ten paired seeds, the changed CLMM-Net must beat the unchanged CLMM-Net by at least 0.03 mean AUROC and 0.03 mean balanced accuracy, with the AUROC higher in at least 8 of 10 seeds. Otherwise it is not adopted and the result goes to NEGATIVE_RESULTS.md (EN and VI).

## Reporting

All rungs, detectors and parts are reported, including those that do not support the transfer. A configuration is not dropped after its result is seen. Z24 has five channels, so conclusions about spatial relations among many sensors are out of scope.

## Amendment 1 (before any run): partition checked against `eadp_split.py`, implementation

- The earlier text said "60-second windows" and counts of 120/30/60/60. The code uses 1,024-sample windows (about 10.2 s), 60 per record, split by setup; counts follow from the number of records. The partition roles (setups 1-4 fit, 5 checkpoint, 6-7 calibration, 8-9 test) match the code. The development part uses healthy test setup 8, the confirmation part setup 9.
- Spectral input: Welch with 256 samples per segment and 50% overlap, bins 2-35 Hz; the five reference bands are the five most prominent peaks of the healthy mean log spectrum, each with half width 0.3 Hz. These values are fixed here.
- VMD is implemented in `z24_diagnosis.py` (two modes, alpha 150, first mode at zero frequency, no dual ascent), applied along the windows of each record. Rung R3 follows the power-share insertion of the preprint; it is a diagnostic reference, not a baseline.
- Detectors for D1 are the seven baselines of `baselines_eadp.py` at the official-recipe budget there (50 epochs, patience 10, batch 32), 10 seeds, PCA-SPE once. A detector that cannot take a rung's input shape is reported as failed, not dropped.
- Not yet verified: that the implementation reproduces the preprint numbers. The first run reports D1-D5 on the development part only; `--confirm` is off by default.

## Amendment 2 (before the confirmation part is scored): the named transfer to CLMM-Net

Chosen by the author after reading D1-D5 on the development part (one seed, so the choice rests on weak evidence; the reasons are below, not a result).

- **Change.** CLMM-Net receives the R2 representation instead of the time-domain input of `baselines_eadp.preprocess`. R2 is exactly as in `z24_diagnosis.represent("R2", ...)`: Welch (256 samples per segment, 50% overlap, bins 2-35 Hz), log10, each channel's log spectrum centred across frequency, low-frequency VMD mode along the windows of each record (two modes, alpha 150), then per-coordinate z-score with mean and SD from the fit windows only. The sequence length of the backbone is set to the number of bins; no other architecture, loss, optimiser, budget (50 epochs, patience 10, batch 60), Local Scan setting or threshold rule is changed. If CLMM-Net cannot run with that one change, the run is reported as failed and the change is not adopted.
- **Comparison.** Changed CLMM-Net (R2 input) against unchanged CLMM-Net (time-domain input, R0), same fit, checkpoint and calibration windows, same seed list (the ten seeds of `z24_diagnosis.SEEDS`), complete input, scored on the confirmation part (campaigns 04, 06, 10, 12, 14, 16 and healthy test setup 9). The acceptance rule of this protocol applies unchanged.
- **Reasons from D1-D5 (development part, 1 seed).** TimesNet on R2 reaches AUROC 0.918 while separating healthy setup 8 from the calibration setups at 0.39, the cleanest case. For PCA-SPE and ModernTCN the healthy separation is 0.64-0.68 on R1-R2, so part of their gain may be setup separation. R3 did not exceed R2. No single reference band or channel carries the signal (D5), apart from one channel (index 3) whose removal lowers PCA-SPE AUROC by 0.10.
- **Limits stated in advance.** Balanced accuracy of TimesNet on R2 was 0.605 (recall 0.26 at the calibration threshold), against AUROC 0.918, so the 0.03 balanced-accuracy condition may fail even if AUROC improves; that outcome is reported as it is. TranAD and ScatterAD were below chance on spectral inputs and are not used as references. The confirmation part has not been scored.
- **Order.** The transfer code is committed first; only then is `--confirm` used (and for the CLMM-Net comparison only).


## Amendment 3 (before the confirmation part is scored): the spectral gain block is switched off in both arms

Amendment 2 could not be run as written: the spectral gain block of CLMM-Net (`hellbridge_spectral_kaggle.py`) computes a Welch spectrum with 512-sample segments of the time series, which does not exist for an R2 input of about 85 bins (and a spectrum of a spectrum has no physical meaning). Decision of the author: switch that statistic off in **both** arms (R0 and R2) and compare the two.

- Implementation: `z24_transfer.disable_spectral_gain()` replaces the statistic by zeros. With complete input none of the reported scores uses it (the `spectral`, `observed_spectrum` and `clmm_spectral` columns do, and are not reported). The smoke test checks at 1,024 samples that the native, paper and Local Scan scores are unchanged by the replacement.
- Consequence to be stated in the paper: with complete input the adapter is inactive, so the reconstruction is the same with and without it, and the paper score equals the native TimesNet score (checked in the smoke test). CLMM-Net with complete input therefore differs from the TimesNet backbone only through the Local Scan block. The comparison of Amendment 2 is thus a comparison of TimesNet plus Local Scan on R2 against the same on R0.
- Reported scores per arm: native TimesNet, paper and Local Scan (CLMM-Net, the score of the acceptance rule). Everything else of Amendment 2 is unchanged, including the acceptance rule, the ten paired seeds and the confirmation part (scored with `--confirm` after this commit).
- Not claimed: that the result transfers to sensor loss or to the full CLMM-Net with its gain head.
