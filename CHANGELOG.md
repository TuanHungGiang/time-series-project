# Changelog

## Unreleased

- Fix q1410 Stage B runner: state-08 training records of Z24 setups 4-9 have 64 windows (12 of 24 records), which stopped the first Kaggle attempt before any score; windows 1-63 are used and the 64th dropped. Protocol (EN, VI) notes the correction.

- Add `scripts/run_z24_within_state.py` (q1410 Stage B): Z24 with fixed upper-tail scores (no label-chosen sign), within-state time-block split of each healthy training record (fit 1-36, reference 38-45, calibration 47-52, within-state test 54-63), cross-state healthy records and damaged test records scored separately; metrics AUROC against H_within and H_cross, healthy-state separation, state-shift cost, Q90 alarm recall/FPR, per-damage-state AUROC, and the paired seed rule. Launcher `experiments/kaggle_z24_within_state.py` (pilot one seed 20270906). Local smoke tests (2 groups, 2 epochs, CLMM family and four baselines) run end to end; their numbers are meaningless. Not run on real Z24.

- q1400 pilot result (seed 20270905, Kaggle): pilot rules failed on both bridges (HellBridge recall at FPR <= 5% drops by more than 0.05; Z24 AUROC 0.20-0.30 with fixed upper tail). Entry added to `NEGATIVE_RESULTS.md` (EN and VI); no confirmation run, no further selection. The earlier Z24 `clmm_paper` 0.696 equals 1 - 0.304, i.e. the label-flipped score.

- Pre-register protocol q1410 (EN and VI): Z24 evaluation with fixed score direction and an explicit healthy-state shift. Stage A re-reads saved scores (fixed vs label-chosen sign, state-shift AUROC, per damage state); Stage B uses a within-state time-block split with ten new seeds. Motivated by `scripts/z24_energy_direction_probe.py`: all 12 healthy val/test records have energy far above the fit distribution, so the label-chosen sign gives energy AUROC 0.856 against 0.144 fixed. Protocol and probe only; no scores or code for Stage B yet.

- Pre-register protocol q1400 (EN and VI): one healthy-only CLMM-Net score head S_w = Z_w + w|Z_E| for Z24 and HellBridge, upper-tail/two-sided directions fixed a priori (no damage label orients any score), w chosen by healthy-session shift on healthy validation windows only, pilot acceptance rules fixed before the run. Add `scripts/run_clmm_two_tail_head.py` (builds on the batch-60 shared runners imported from the Codex commit 270b150) and `experiments/kaggle_clmm_two_tail_head_1seed.py`. Synthetic checks of selection (test rows ignored) and judgement pass; the one-seed Kaggle run is pending.

- Add `experiments/kaggle_group_removal_2gpu.py`: q1360 whole-group removal over ten seeds on T4 x2 (five seeds per GPU in separate folders, then one merge pass that reuses the finished folders). Settings of the protocol unchanged. Not yet run.

- Add `z24_transfer.py` (q1390 Amendment 2-3): CLMM-Net with Local Scan on R0 vs R2 input, ten paired seeds, spectral gain statistic switched off in both arms, acceptance rule in `decide`; Kaggle launcher `experiments/kaggle_z24_transfer.py`. Not yet run on real Z24.

- q1390 Amendment 2: the named transfer is CLMM-Net with the R2 input (centred log-Welch + VMD), compared with the unchanged time-domain CLMM-Net over ten paired seeds on the confirmation part; recorded D1-D5 findings from the first Kaggle run (1 seed, development part). Confirmation part not scored.

- Add `z24_diagnosis.py` for q1390: rungs R0-R3 (time, uncentred log-Welch + VMD, centred, + power shares), D1-D5 on the development part, `--confirm` off by default, `--smoke-test`. Amendment 1 to the q1390 protocol corrects the window definition (1,024 samples) and fixes the spectral parameters. Not yet run on real Z24.

- Pre-register protocol q1390 (Z24 only, complete input): EADP partition with fixed development and confirmation campaigns, representation rungs R0-R3, diagnostics D1-D5, and one named transfer to CLMM-Net with a fixed acceptance rule. Protocol only; no code or results.

- q1370 runner scores complete input only by default; random channel loss is behind `--sensor-loss` (author decision). The first Kaggle run still had the 10, 30 and 50% columns because the code scored them.

- Kaggle launchers q1370 run one runner process per GPU on T4 x2 (timesnet, tranad, scatterad, pca_spe on GPU 0; clmm, moderntcn, cnn_ae_1d, ar5_msd on GPU 1), then a merge pass that reuses the finished folders. The protocol check ignores the model list so processes can share one output folder. Same seeds and code, so results do not change; only wall time. Not tested on Kaggle.

- Remove energy-only, random, Relative Energy, S2 and S3 from the q1370 and q1380 protocols by author decision: `--views` now defaults to off and the Kaggle launchers no longer run Relative Energy. The code stays available behind `--views`.

- q1380 Amendment 1 (protocol only): recording-identity test, fixed controls, worst-state reporting, paired input comparison, QUGS A limit and a reading rule.

- Pre-register protocol q1380 (held-out healthy session on HellBridge, complete input only, time and log-Welch input families, hypotheses H1-H2 with failures to NEGATIVE_RESULTS). Protocol only; no code or results.

- q1370 score views: `score_views.py` and `--views` add energy-adjusted (S2) and two-sided (S3) scores for every detector, energy-only and random controls, and pAUC 0.05 (energy E uses z-scored channels, scaled on the healthy fit windows; `evaluate` gets an optional `extend` hook; raw scores unchanged). Synthetic check only; Local Scan stays a CLMM-Net block only (not applied to baselines).

- q1370 Amendment 1 (EN and VI protocol only, no code yet): score parity for all detectors. The raw score stays primary; energy-adjusted (S2) and two-sided (S3) views, energy-only and random controls, pAUC 0.05 and balanced accuracy are added with one shared rule, and Local Scan is an ablation row on the channel-wise baselines. The q1350 S2 numbers on QUGS A are marked exploratory.

- q1370: cap every deep model at 50 epochs with early stopping (patience 10 on healthy validation loss, best epoch restored); TranAD validation uses the phase-2 error. `--max-epochs 0` keeps the official budgets.

- Add protocol q1370: TimesNet, ModernTCN, TranAD, ScatterAD and CNN-AE trained with their official input length, architecture, optimiser, schedule, epochs and checkpoint rule on stride-1 sub-windows; AR(5)-MSD (Svendsen 2022); measured-channel damage indices; per-window scoring for TimesNet-1024 and CLMM-Net; a one-seed batch-60 Kaggle launcher. Only syntax checks were run; results are pending.

- Add the q1360 whole-group sensor removal runner and Kaggle launcher. It retrains the q1350 models with the same seeds, scores fixed groups, group pairs and size-matched random masks, and writes endpoint tables E1-E5, a score-shift diagnostic and heatmaps. Synthetic checks passed; real results are pending.

- Pre-register whole-group sensor removal on QUGS A and HellBridge (q1360-group-removal-v1): fixed sensor groups, size-matched random controls, excess-drop endpoints and a score-shift diagnostic. No code or results yet.

- Evaluate matched observed-channel and all-slot residual scores and compare fixed healthy-priority sensor-loss groups with random masks on QUGS A and HellBridge. Save per-state results, healthy proxy ranks and model weights.

- Extend the QUGS and HellBridge single-sensor sweep to every matched baseline and CLMM Local Scan. Save matched native and healthy-only two-tail results and paired comparisons with deterministic controls.

- Add a QUGS A and HellBridge single-channel loss sweep for TimesNet and CLMM with per-state metrics, signed clean-relative changes, figures, and weights. Compute the gain center for a one-channel loss from the matching healthy reference mask.

- Add a from-scratch ten-seed Kaggle launcher for the batch-48 QUGS A and HellBridge comparison. Save numeric plot inputs, native ROC/PR coordinates, paired deltas and PDF figures without changing the benchmark calculations.

- Audit QUGS and HellBridge baseline scores and add paired observed-channel rescoring for reconstruction baselines.

- Add a matched QUGS and HellBridge benchmark with before/after sensor-loss plots, paired scoring metrics and early-stopped baseline runs.

- Allow larger training batches in the 50-epoch CLMM and baseline benchmark while keeping evaluation batches fixed.

- Finish the CLMM whitening initialization after adapter early stopping, before calibrating or scoring.

- Add a 50-epoch budget with healthy-validation early stopping for all neural baselines and the CLMM-Net backbone and adapter.

- Restore the shared detector and adapter-loss callback required by the Kaggle manuscript benchmark.

- Add a matched three-seed comparison of manuscript CLMM-Net and six baselines, with backbone and adapter loss histories.

- Add a three-seed, five-epoch matched benchmark for band-whitened CLMM and the seven manuscript baselines, with per-epoch losses and per-mask and per-seed performance.

- Add a one-seed, two-bridge test of band-specific residual whitening on a shared TimesNet backbone, with a matched per-band diagonal control and the manuscript AUC targets.

- Record interim CLMM head-split results (HellBridge 3 seeds, Z24 2 seeds): the HellBridge gain appears equally on complete input (+0.049) and at 50% loss (+0.048) and comes from residual whitening; the error-change term and the adapter change AUC by under 0.001. Final verdict waits for ten seeds.

- Add `clmm_head_split.py` (protocol `docs/en/protocol_clmm_head_split.md`): the manuscript's ten-seed CLMM-Net run with the whitening head also fitted on complete input and the score split into whitened energy, error change and adapter, with a locked rule for loss specificity and component contributions.

- Add `timesnet_spectral_head.py` (protocol `docs/en/protocol_timesnet_spectral_head.md`): TimesNet scored by the squared Hellinger distance between unit-power Welch spectra (0.5-30 Hz) of window and reconstruction, against the MSE head on the same weights, one seed, with Z24 within-setup AUROC.

- Record the TimesNet EADP improvement run (code 1f2650c, Kaggle, 3 seeds): no arm passes. Z24 AUROC base/long/whiten/long_whiten 0.714/0.703/0.622/0.598; HellBridge 0.932/0.901/0.944/0.918. TimesNet stays as is.

- Add `timesnet_eadp.py` (protocol `docs/en/protocol_timesnet_eadp.md`): TimesNet on the EADP partition with a 200-epoch budget and a whitened per-channel reconstruction score (Ledoit-Wolf on checkpoint windows), judged on Z24 AUROC with HellBridge as a no-loss condition, three seeds.

- Record the EADP spectral run (code 4602ebf, Kaggle): HellBridge AUROC 1.000 for pca_relative, pca_pairs and the spectral autoencoder (healthy test windows come from the fit recordings; every damage window scores above every healthy one). Z24 AUROC 0.720 / 0.499 / 0.444. Rules 2 and 3 fail.

- Record the EADP baseline run (code 553dec4, Kaggle, 3 seeds, 42 runs): best baseline by the locked rule is TimesNet (mean AUROC 0.8232 over both bridges; HellBridge 0.9286, Z24 0.718). PCA-SPE has the highest Z24 AUROC (0.7545). On Z24 every model has BA 0.49-0.54 with recall about 0 at the calibration threshold; ScatterAD stopped at epoch 1 in every run.

- Add `plot_baselines_eadp.py`: nine figures with their data tables (partition, preprocessing, learning curves, metrics by model, ROC, score distributions, best-baseline score sequence, alarm rate per damage state, cost) from the EADP baseline run, which now also saves the partition, figure data and parameter counts.

- Add `baselines_eadp.py` (protocol `docs/en/protocol_baselines_eadp.md`): PCA-SPE, LSTM-AE, TranAD, TimesNet, ModernTCN, ScatterAD and CNN-AE 1D on the EADP partition of both bridges with one common preprocessing (band-pass 0.5-30 Hz, window RMS normalisation, fit z-score), at most 50 epochs with early stopping on checkpoint windows (patience 10), three seeds, and a locked rule naming the best baseline.

- Add `eadp_split.py` (protocol `docs/en/protocol_eadp_split.md`): relative-spectrum PCA, pair-feature PCA and the two-branch spectral autoencoder on the data partition of the EADP preprint (Z24 AVT setups 1-4/5/6-7/8-9 of state 01; HellBridge P2_NM_Z chronological 70/10/10/10 of the active UDS windows), with AUROC, pAUC0.05, balanced accuracy and an autoencoder non-inferiority rule.

- Add the band-wise deflection shape check (`fdd_shape.py`, protocol `docs/en/protocol_fdd_shape.md`): relative-spectrum PCA-SPE (baseline 0.8161 Z24 AVT, 0.7351 HellBridge) against the same PCA with complex pair coherency or with the dominant cross-spectral eigenvector of each band, rule on both bridges.

- Record residual band attention (bd3d786) as a negative result: identical scores to the cross-spectral PCA; complex coherency itself gains +0.056 on Z24 AVT and +0.023 on HellBridge.

- Record protocol v3.1 on Z24: relative-spectrum PCA-SPE 0.904 against 0.797 for TimesNet over 36 held-out healthy records (repeats the HellBridge ordering); the cross-sensor ridge (0.833) and its stability-weighted variant (0.838) fail their rules and go to the negative results.

- Add protocol v3.1 on Z24 (five reference channels R1V, R2V, R2L, R2T, R3V; 36 held-out healthy records): PCA-SPE, cross-sensor ridge, stability-weighted ridge and TimesNet, with record-level AUC and two-sided healthy separation; plus a HellBridge companion run of the stability-weighted ridge.

- Record the 75-channel detector ladder as a negative result: no arm beat PCA-SPE (0.735) by the locked rule; cross-sensor ridge 0.761 with a wide interval and strong dependence on which healthy recording is held out.

- Add a detector ladder on the 75-channel relative spectrum of HellBridge: PCA-SPE, Ledoit-Wolf Mahalanobis, nearest neighbour, MLP autoencoder, leakage-free cross-sensor ridge and excitation-masked PCA, with a locked candidate rule.

- Add the 40 against 75 channel comparison on HellBridge (TimesNet and transmissibility PCA-SPE, single and pooled training, axis-wise PCA variants), saving every window score and adding recall at fixed false-alarm rates.

- Record the TimesNet blocks check (FiLM sensor levels, sensor attention) as a negative result: 0.544 against 0.570 for TimesNet over ten folds.

- Add TimesNet with re-injected sensor levels (FiLM from relative log standard deviations) and iTransformer-style sensor attention on HellBridge, with a locked decision rule.

- Add stage 1 of the transmissibility detector protocol: PCA-SPE, Mahalanobis, kNN, autoencoder and finer-resolution variants on HellBridge, with the Z24 confirmation rule fixed in advance.

- Add TimesNet with nearest-neighbour scoring on encoder embeddings and fusion with pooled transmissibility PCA-SPE on HellBridge, with a locked decision rule.

- Add auxiliary sensor classification with nearest-neighbour scoring on HellBridge (anomalous-sound-detection recipe: AdaCos head on (regime, sensor) labels, cosine kNN) with a locked decision rule.

- Add modal-feature outlier analysis on HellBridge (frequency domain decomposition, Mahalanobis distance, PCA removal of benign variation) with a locked decision rule.

- Add session-invariant TimesNet training (gradient-reversal session classifier and cross-session MixStyle) with a locked decision rule on HellBridge and Z24.

- Add overlapping training windows, session-like augmentation and resampling as input options for the protocol v3 baselines.

- Train the protocol v3 baselines with whole-fit-set batches, batched TranAD and sparser validation logging.

- Lock evaluation protocol v3 (held-out healthy recording on HellBridge, label-free score direction on Z24) and train the published baselines under it.

- Add failure diagnostics for the published baselines on HellBridge.

- Add a split leakage audit and a preprocessing-by-baseline benchmark trained to a fixed update budget on both bridges.

- Add a one-factor-at-a-time SSRL ladder from the authors' split to a held-out healthy session.

- Add a runner that applies the authors' SSRL model to HellBridge and Z24 under their split and under held-out healthy recordings.

- Add a Z24 replication of the multi-session check across ambient and shaker excitation.

- Add leave-one-healthy-recording-out training on HellBridge with single, multi-session and cross-regime pools.

- Add spectral and transmissibility-like inputs and the four shorter HellBridge regimes to the recording check.

- Run the matched baselines in the HellBridge recording check with a five-epoch or fixed-update training budget, with loss logs and the energy floor.

- Add a training-free signal-energy floor on the matched baseline protocol for both bridges.

- Add a HellBridge recording-leakage check that trains detectors on one healthy recording and scores the other, and start `NEGATIVE_RESULTS.md`.

- Add a HellBridge sensor-set detector that leaves missing sensors out of attention, with zero-fill and retrained-subset comparisons on the step-0 masks.

- Pool the step-0 retrain check over seeds and report recovered AUC as a ratio of means, keeping the pre-registered per-mask statistic labelled invalid.

- Add a step-0 HellBridge check that retrains CLMM on the sensors each mask retains and compares it with the all-sensor model under that mask.

- Add a step-0 robustness report that separates a general whitened-head advantage from robustness to sensor loss.

- Add step-0 sanity checks: CLMM diagonal and whitened residual heads scored with an empty mask, and a HellBridge PCA-SPE fill-value and sensor-dominance audit.

- Add an eight-figure PCA-SPE sensor-loss report with Z24 single-location and matched-mask audits.

- Isolate mean Welch log power in the locked Z24 sensor-loss protocol and export matched validation and test AUC.

- Add a matched Z24 comparison of native samples and Welch spectral shape under whole-sensor loss.

- Compare zero-fill PCA-SPE, observed-only projection, and healthy subset refits under matched sensor loss on both bridges.

- Add a full-response 1,024-point PCA-SPE benchmark and figures explaining paired ranking and threshold-dependent alarm changes through 90% whole-device loss.

- Plot test decisions relative to validation thresholds, alarm transitions by damage state, and the sampled Z24 scores underlying selected record decisions.

- Add full-response Z24 inputs with fixed references, whole-location nested removal, and separate logging of natural and simulated missingness.

- Add a matched three-seed 128-point benchmark of CLMM whitening, baselines and ablations with optional native-resolution controls and paired sensor-loss reports.

- Added a one-seed diagnostic for training and held-out healthy loss on both bridges.

- Added per-epoch training loss logs and Kaggle diagnostic figures for the matched baselines.

- Added a three-seed baseline pilot using the same 1,024-point inputs, nested sensor masks, and alarm calibration as CLMM whitening.

- Added the resumable ten-seed experiment for paired CLMM whitening on both bridges.

- Restored the selected baseline roster in the archived reporting table after removing USAD.

- Added a one-seed Z24 and HellBridge transfer check for the unchanged residual-whitening head.

- Added a HellBridge masked residual-whitening head, diagonal comparator, and protocol-labeled baseline comparison.

- Added a HellBridge within-window spectral consensus variant with paired low-FPR comparisons.

- Added a HellBridge low-FPR spectral scoring pilot with bounded adjustments and paired alarm diagnostics.

- Fixed initialization of the native TimesNet detector in the HellBridge spectral and gain-preserving pilots by explicitly disabling layer probes.

- Added the HellBridge gain-preserving spectral head with a clean-input gate and direct reuse of historical spectral scores.

- Added the 1024-point HellBridge spectral reconstruction pilot, six paired score heads, and healthy rank threshold comparisons.

- Added an optional per-sensor healthy normalization head and paired comparison with pooled reconstruction MSE on both bridges.

- Added a focused Z24 01-FVT audit that separates sensor selection, masked input, and adapter effects on reconstruction error.

- Added a two-bridge Q90 threshold audit over targeted and nested random masks, with healthy validation score and normalization diagnostics.

- Added a one-seed Kaggle comparison of adapted reconstruction, marginal gain, and conditional gain residuals on Z24 and HellBridge with separate healthy threshold calibration.

- Added a Kaggle scoring trial for graph Laplacian energy and gain variance at clean and cumulative 30/50% sensor loss on Z24 and HellBridge.

- Added layer and score diagnostics for the original CLMM gain head under the benchmark masks.

- Added a healthy-median centered gain-head ablation and a Kaggle launcher for the targeted masks.

- Display and export CNN-AE metrics as mean ± sample standard deviation across seeds.

- Added the optional one-dimensional CNN autoencoder baseline and a one-cell Kaggle runner using the targeted protocol.

- Added a one-cell Kaggle comparison of the post-block gain head and native TimesNet under the targeted baseline protocol.

- Save targeted baseline checkpoints before scoring and export reproducible figures, plot data and per-seed Kaggle reports.

- Added a resumable two-bridge baseline sweep for single and cumulative sensor removal, with per-seed metrics and scientific figures.

- Added a paired USAD transfer trial for the CLMM residual adapter and gain-based score on both bridges.

- Added a matched scoring-head trial using sensor-level reconstruction gains from the residual adapter, with paired controls and healthy-only gain references.

- Added a paired on/off audit for a learned residual adapter after TimesBlock 2, including class-wise score changes and shifts before and after LayerNorm.

- Added a center-only latent ablation and paired comparisons for the two-bridge TimesNet experiment.

- Added a two-bridge CLMM–TimesNet experiment for exact-mask latent normalization and observed spectral pair evidence, with paired ablations at 10/30/50% sensor loss.

- Added per-layer healthy–damage separation metrics to the native TimesNet diagnostic.

- Added native-signal exploratory analysis and sensor-pair plots for Z24 and HellBridge.

- Added a paired native-resolution ablation of sensor dropout and availability embedding on both bridges.

- Added a native 1024-point TimesNet diagnostic with no resampling for both bridges.

- Added a two-bridge TimesNet layer diagnostic and failure-mode figure.

- Added a controlled 128/256/512-point HellBridge resolution ablation under clean and 50% sensor-loss conditions.

- Added visual diagnostics for paired TimesNet and mask-aware TimesNet runs on Z24 and HellBridge.

- Added the installable CLMM–TimesNet pipeline and the two-bridge configuration.
- Added dataset provenance, a single-cell Kaggle notebook, and an experiment-first output layout.
- Registered the seven-variant clean and nested sensor-loss ablation. Real-data results are pending.
- Archived the earlier root-level experiments and Kaggle wrappers. The active CLMM–TimesNet package, notebook, and manuscript remain in the research layout.
