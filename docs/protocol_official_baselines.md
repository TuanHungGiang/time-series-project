# Protocol q1370: baselines run as their official code does

Code: `src/clmm_timesnet/official_baselines.py`, `src/clmm_timesnet/official_benchmark.py`.
Launcher: `experiments/kaggle_official_baselines_1seed.py` (one seed, training batch 60).

## Why

The q1350 runner trained every network on whole 1,024-sample windows at batch 48. With 32 (QUGS A) or 50 (HellBridge) fit windows this gave one or two optimiser steps per epoch. TranAD and ScatterAD also differed from their official code, reconstruction baselines scored zero-filled channels, and TimesNet chose its periods from batches that mixed test windows.

## What each baseline now follows

| Model | Input length | Optimiser, rate, schedule | Epochs, checkpoint | Official source |
|---|---|---|---|---|
| TimesNet | 100 | Adam 1e-4, type1 (halve each epoch after the second) | 3, best validation, patience 3 | TSLib `scripts/anomaly_detection/PSM/TimesNet.sh`; d_model 64, d_ff 64, e_layers 2, top_k 3, num_kernels 6 |
| ModernTCN | 100 | Adam 3e-4, type1 | 2, best validation, patience 10 | `ModernTCN-detection/scripts/SWaT.sh`; patch 8/4, blocks [3], kernels 51/5, dims 128, dw_dims 256, RevIN without affine |
| TranAD | 10 (window ending one step before t) | AdamW 1e-4, weight decay 1e-5, StepLR(5, 0.9) | 5, last epoch | `src/models.py`, `main.py`; epoch-weighted two-phase loss, no shuffling, min-max scaling on training data |
| ScatterAD | 110, temporal edges of radius 1 | Adam 1e-4 | 10, last epoch | `scripts/MSL.sh`, `solver.py`; hidden 512, two GAT layers, score 1/min distance + temporal inconsistency |
| CNN-AE 1D | 288 | Adam 1e-3 (eps 1e-7) | up to 50, early stop patience 5, last epoch | Keras `timeseries_anomaly_detection.py`; MSE training, MAE score |
| AR(5)-MSD | whole window | AR(5) per channel, Mahalanobis distance | 20 noisy copies at SNR 20 | Svendsen et al. (2022) |
| PCA-SPE | whole window | PCA, 95% variance | - | - |

## Changes that apply to every model

- Shared epoch budget (launcher default): every deep model runs at most 50 epochs and stops after 10 epochs without a lower healthy-validation loss; the best epoch is restored. This replaces the official epoch counts and last-epoch rules in the table. TranAD's validation loss is the phase-2 error, the quantity that is scored, so epochs are compared on one objective. `--max-epochs 0` restores the official budgets.
- The training batch is the same for all models (60 in the launcher; the official scripts use 128).
- Training uses every stride-1 sub-window of the healthy fit windows. The healthy reference windows play the role of the official validation split.
- A 1,024-sample window is scored by tiling it with non-overlapping sub-windows, with the last tile aligned to the window end. Per-step scores are averaged where tiles overlap, then over time.
- A missing channel is set to zero after z-scoring. The damage index averages error over the measured channels only. ScatterAD scores time-step nodes, so it has no channel average.
- Each window is scored on its own. TimesNet-1024 and CLMM-Net are scored with batch 1.

## Deviations from the official code

- ScatterAD: the official `center` is a 1-D vector normalised with `norm(dim=1)`, which raises an error. It is created as `[1, hidden]`, the shape the rest of the code assumes. The official model reads a PyG `Batch`; here it receives node features and edges directly.
- TranAD runs in float32 instead of float64. The learning rate is SMD's value (1e-4); the official value depends on the dataset.
- Official thresholds that use the test set (TSLib, ModernTCN and ScatterAD anomaly ratio, TranAD POT) and point adjustment are not used. Every method uses the same healthy calibration threshold.
- The validation split is the healthy reference set, not the last 20% of the training series.
- AR(5)-MSD uses fit and reference windows for training. The Monte Carlo threshold from the paper is not used, because all methods share the calibration threshold.

## CLMM-Net

CLMM-Net and its TimesNet-1024 backbone are unchanged. The launcher gives them the same cap (50 epochs, patience 10) at the shared batch. A training batch of 60 is larger than both fit sets, so the backbone takes one optimiser step per epoch on both datasets. This should be reported with the results.

## Status

Only syntax checks have been run on the code; it has not been trained or scored yet. Results are pending.

## Amendment 1: score parity and controls (written before the q1370 run)

Why: in q1350 the raw scores of ModernTCN, TranAD, PCA-SPE, CNN-AE and ScatterAD ranked damaged windows below healthy ones on QUGS A (ROC-AUC 0.17 to 0.34). Their scores follow the input energy of the window (Spearman with energy 0.92 to 1.00 for ModernTCN, TranAD and PCA-SPE), and on this split every damage state has a lower median energy than the healthy test windows. QUGS A has one healthy recording, so the energy gap cannot be assigned to damage alone.

Rules, fixed before any q1370 result is read:

1. **Primary view.** The raw score of each detector, flagged when above the healthy-calibration threshold. It is unchanged and is the table in the main text. No score direction is chosen from damage labels.
2. **Secondary views, computed for every detector with the same rule, reported side by side.**
   - S2, energy-adjusted score: s* = s - (a + b log E), E = mean squared input of the window, a and b fitted by least squares on the healthy calibration windows only. Direction stays "high is anomalous".
   - S3, two-sided score: |s - median(s on healthy calibration windows)|.
   A secondary view is never substituted for the primary one for a single model.
3. **Provenance of S2.** An S2 run on the stored q1350 checkpoints for QUGS A was seen on the test windows (AUROC TranAD 0.76, ModernTCN 0.79, ScatterAD 0.35, CNN-AE 0.41, TimesNet 0.89, CLMM-Net 0.91). It is exploratory. The q1370 run is the first evaluation of S2 on HellBridge and on retrained models, and a gain is claimed only if it appears on both datasets for the recall and the false-positive rate at the healthy threshold as well as for ROC-AUC.
4. **Controls reported in every table.**
   - Energy-only detector: score = log E of the window.
   - Random detector: uniform random score with a fixed seed.
   - Relative Energy (unchanged).
   - AU-PR is read against the prevalence baseline (QUGS A 352/400 = 0.88; HellBridge 640/720 = 0.89).
5. **Metrics.** ROC-AUC, AU-PR, partial AUC up to FPR 0.05 (McClish standardised), balanced accuracy, precision, recall, F1, recall at FPR <= 5% and the false-positive rate at the healthy threshold, mean and sample SD over seeds.
6. **Local Scan on baselines (ablation).** The Local Scan head, with the same constants as in CLMM-Net, is applied to the per-channel reconstruction error of the channel-wise baselines (ModernTCN, TranAD, CNN-AE). It is a separate row and does not replace any baseline.
7. **Budget parity.** CLMM-Net, TimesNet and every baseline use the shared cap of 50 epochs with early stopping, the same batch, the same ten seeds and the same calibration windows. No hyperparameter is chosen on test windows. If a grid is added later, it is chosen on healthy validation loss only and CLMM-Net receives the same grid.

Failures (a secondary view that lowers ROC-AUC, a control that matches CLMM-Net) are recorded in NEGATIVE_RESULTS.md.

Implementation status of Amendment 1 (`src/clmm_timesnet/score_views.py`, `--views`, on by default): S2, S3, the energy-only and random controls, pAUC 0.05 and the existing balanced accuracy are implemented and pass a synthetic check (raw view identical with and without the hook). Views are written as extra methods named `<name>__s2` and `<name>__s3`, and the controls `energy_only` and `random`, in the same `scores.csv.gz` and metric tables. Rule 6 (Local Scan on the channel-wise baselines) is not implemented yet because the baselines do not expose per-channel errors; it stays pending. Nothing has been trained or scored with this code.
