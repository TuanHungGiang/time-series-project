# Protocol q1400: one healthy-only score head for CLMM-Net on Z24 and HellBridge (q1400-two-tail-head-v1)

Status: written before any q1400 run. Code is committed with this protocol. The first run is one seed (20270905) on both bridges.

## Why

The batch-60 run of 2026-12-10 (seed 20270905, 50 epochs, patience 10) showed three problems of the current CLMM-Net score `clmm_paper`:

1. Z24: with complete input the adapter is inactive, so `clmm_paper` equals TimesNet (AUROC 0.696). A training-free energy of the zero-filled tensor reaches 0.860 and the LSTM-AE row is reproduced by a constant zero reconstruction (0.8825 versus 0.8823 at 50% loss).
2. HellBridge: the same energy gives 0.52-0.54, while `clmm_paper` reaches 0.78-0.86. No single head from that run works on both bridges.
3. The Z24 score direction in the existing runners is chosen with labelled validation records (damaged records are in the validation split), which a healthy-only method cannot do.

This protocol defines one head, one direction rule and one selection rule that use healthy data only, and states how the run is judged before it is run.

## Disclosure of what was already seen

The test metrics of seed 20270905 for `clmm_paper`, `timesnet_native` and the energy scores on both bridges were seen before this protocol was written. The candidate family below was therefore chosen after seeing that run. The weights are not chosen on any test window (rule below), but the pilot is not a clean confirmation. The confirmation uses ten seeds that have not been run with these heads (20270906 to 20270915) and is reported separately.

## Data and training (unchanged)

Identical to the 2026-12-10 run: Z24 EADP partition (18 acquisition groups, intact campaign 01 for fit, reference, calibration; test as in `eadp_split.py`), HellBridge P2_NM_Z (windows of 1,024 samples), masks 10/30/50% random whole-channel loss plus complete input, TimesNet backbone with 2 TimesBlocks and d_model 64, adapter with 32 hidden units, batch 60, at most 50 epochs for the backbone and for the adapter, patience 10, best epoch restored, same alarm thresholds (Z24 Q90 of healthy mask-matched calibration scores, HellBridge nominal FPR 5%). Nothing in training changes.

## The head (fixed a priori)

For a window under a mask, with Z_w the whitened-residual score `clmm_paper` as defined in the manuscript (upper tail only, no flip) and Z_E the energy of the observed channels (stability-weighted, standardized by the healthy reference median and MAD, as in `run_clmm_weighted_energy_shared.py`):

S_w = Z_w + w · |Z_E|,  w in {0, 0.5, 1, 2, 4}.

- Direction: both terms are fixed upper-tail terms; |Z_E| is two-sided, because the sign of an energy change under damage is not known without damage labels. No damage label and no damaged record is used to orient any score of this protocol. The label-validated direction of the existing runners is reported only as a diagnostic column (`energy_weighted_oneside_diag`).
- Z24 `clmm_paper` is the upper-tail variant, so it can differ from the 2026-12-10 `clmm_paper`, which used a label-chosen lower tail on some groups.
- Controls reported with the same masks: `timesnet_native` (baseline convention of the existing evaluator, label-oriented on Z24, kept as is and marked), `energy_zero_filled_two_tail` (zero-prediction control, uniform weights), `energy_weighted_two_tail` (w = infinity), and every S_w.

## Selection of w (healthy data only, fixed before the run)

Per bridge, compute the session shift of each candidate on healthy validation windows only (split = val and label = 0; the function asserts that no other rows are used):

shift(w) = max over loss conditions of the mean over replicates of (max_s med_s − min_s med_s) / max(median_s MAD_s, 0.05 · pooled SD),

where s indexes healthy sessions: acquisition groups with healthy validation records (Z24), or the recordings in the healthy validation set (HellBridge). If only one session exists, the sorted calibration windows are split into two contiguous halves. Select the w with the smallest shift(w); ties within 0.01 go to the smaller w. The chosen w is written to `selection.json` before the test metrics are computed. Lower shift means the score depends less on which healthy session it is evaluated on. This criterion cannot measure detection power; it only removes heads that mistake session identity for a signal, which is the failure found in the q1390 diagnosis.

## Pilot judgement (seed 20270905), fixed before the run

At 30% and 50% loss on each bridge, the selected head is accepted for the ten-seed confirmation only if all hold:
1. AUROC of the selected head is at least that of `timesnet_native` and of `clmm_paper` upper-tail.
2. Recall at the low-FPR limit (Z24 FPR 0; HellBridge FPR at most 5%) is not lower than that of `timesnet_native` by more than 0.05.
3. AUROC of the selected head is within 0.02 of or above the best control among `energy_zero_filled_two_tail` and `energy_weighted_two_tail`.

If condition 3 fails, the manuscript does not claim the head is best on that bridge; if conditions 1 or 2 fail on either bridge, the result goes to `NEGATIVE_RESULTS.md` (English and Vietnamese) and no further selection is made on this seed. The pilot test numbers are never used to change the candidate set, w grid or rules above.

## Reporting

All columns and all w values are reported; one seed has no confidence interval and is called a pilot. Z24 recall is reported at the alarm threshold (`recall`), and the recall at FPR 0 (`recall_low_fpr`) is labelled as a diagnostic, never mixed with it.

## Out of scope

Local Scan is not part of this pilot (the pilot isolates the head). Sensor-loss conditions other than 10/30/50% random loss are not run.
