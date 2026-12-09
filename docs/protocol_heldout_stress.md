# Protocol q1380: held-out healthy session (q1380-heldout-stress-v1)

Status: written before any run. Code and results are pending.

## Why

On complete input and with the training session also supplying calibration and test windows, several detectors reach very high ROC-AUC (spectral inputs reach about 0.99 on part of QUGS A in exploratory runs seen on test windows). That setting leaves little to separate detectors. It also shares a healthy recording between fit, calibration and test windows, which the literature on leakage warns against. The protocol raises the difficulty on principled grounds that are fixed here, not tuned on results. Sensor loss is not part of this protocol (decided by the author: random loss did not consistently degrade detection).

## Settings (all detectors, both datasets)

1. **Held-out healthy session (HellBridge).** Fit (50) and reference (10) windows come from `MVS_P2_UDS_NM_Z_01` only. Calibration windows are the first 40 windows of `MVS_P2_UDS_NM_Z_02`; healthy test windows are its last 40. Damage test windows are unchanged (DS1-DS8, 80 each). Qatar has one healthy recording, so a session hold-out is not possible there; QUGS A keeps the chronological blocks of q1370 and states this limit.
2. **Complete input only.** All channels are measured; no channel is removed or masked.
3. **Input families, declared once.**
   - Family T: time-domain input with the q1370 recipes.
   - Family S: log-Welch spectra per channel (Hann window, 256 points, 50% overlap, all bins up to Nyquist, no peak picking), the same rule on both datasets.    Every detector listed in q1370 runs in Family T. The deep baselines and the training-free controls also run in Family S. CLMM-Net runs in Family T only; a spectral CLMM-Net is not part of this protocol, and tables mark it as absent rather than compare unlike inputs silently.
4. **Views and controls** as in q1370 Amendment 1: raw score primary, S2 and S3 secondary, energy-only and random controls.
5. **Metrics.** ROC-AUC, pAUC 0.05, AU-PR with the class-prevalence baseline, balanced accuracy, recall, FPR at the healthy threshold, recall at FPR <= 5%, per state alarm rate; mean and sample SD over ten seeds. FPR at 1% is not reported because 40 calibration windows cannot resolve it.
6. **Budget.** Shared cap of 50 epochs, early stopping patience 10, same batch and seeds for every detector. No hyperparameter is chosen on test windows.

## Hypotheses, stated before the run

- H1: moving calibration and test to a held-out healthy recording lowers recall at the healthy threshold and raises FPR for most detectors, and the spread between detectors changes.
- H2: detectors on Family S inputs keep a higher ROC-AUC than the same detectors on Family T inputs under the held-out session.

Any of these can be false. A hypothesis that fails, or a baseline that matches or beats CLMM-Net, is reported as it is and written to NEGATIVE_RESULTS.md (EN and VI). The paper does not remove a setting after seeing its outcome.
