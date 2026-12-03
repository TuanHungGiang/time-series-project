# Cross-spectral detectors on Z24 and HellBridge

This is a development experiment. Z24 AVT was chosen as the primary Z24 subset after v3.1. Z24 FVT and all 36 folds are reported alongside it.

## Data
- Reuse the loaders, 1,024-point windows, held-out recording folds, and pooled healthy fit and reference windows from protocol v3.1. Keep the 5 Z24 reference channels and 75 HellBridge response channels.
- Z24 uses all 10 unordered channel pairs. HellBridge uses the 17 co-located AG y/z pairs with both axes. The ordering of pairs is fixed.
- The log Welch PSD uses 100 Hz, segments of 256 samples, 128 overlap and 75 bins from 0.5 to 30 Hz. Use the same settings for the cross-spectral density. Divide cross-power by the geometric mean of the two auto-powers. Average complex coherency in 15 consecutive blocks of five bins. The complex feature contains the real and imaginary parts. The magnitude control uses the absolute value of those same complex averages.
- Standardise using healthy fit windows only. Before concatenation divide each standardised feature block by the square root of its number of features.

## Arms
1. pca_relative: reproduce the pooled relative-spectrum baseline with PCA retaining 95% variance.
2. pca_complex_only: PCA on pooled complex coherency alone.
3. pca_relative_magnitude: PCA on relative PSD and pooled coherency magnitude.
4. pca_relative_complex: PCA on relative PSD and complex coherency.
5. band_transformer: one small Transformer trained on exactly the inputs of pca_relative_complex. One token contains the relative power and pair features for one frequency band. Hide all features in bands whose index belongs to one of three fixed interleaved groups and predict their features from the visible bands. Score each band once using that group's masked squared residual. Use width 32, four heads, one encoder layer, feed-forward width 64, dropout 0.1, AdamW with learning rate 0.001 and weight decay 0.0001, batch size 32, 30 epochs, and seed 20270905. Select the epoch by masked score on healthy reference windows only.

## Readout
- Report window AUC, recall at diagnostic FPR 5% and 10%, calibration-threshold recall and FPR, two-sided healthy separation, and median-score record AUC. Log per fold, regime or excitation, and damage state.
- A candidate on Z24 AVT or HellBridge reaches at least +0.03 window AUC over pca_relative without lower recall at FPR 10% and without increasing healthy separation by more than 0.05. This is a screening rule, assessed separately on each bridge. Also compare pca_relative_complex to pca_relative_magnitude and band_transformer to pca_relative_complex. The latter comparison concerns the complete learned detector, which changes both learning objective and scoring.
- Grouping of available sensor inputs and missing-sensor stress tests are outside this first experiment.
