# Current research state

Step 0 of the mask-robust scoring plan is in `src/clmm_timesnet/step0_sanity.py`. The `whitening` subcommand fits the CLMM residual metric for the empty mask as well, because the existing diagonal and whitened heads fall back to the adapter-MSE score when no sensor is missing. Masked conditions are unchanged. The `pca` subcommand audits the HellBridge PCA-SPE recall drop. It reports, per mask, healthy score level, fill values, the residual share of the removed axes, sensor dominance, and an observed-axes-only variant. Real-data results are pending.

The `retrain` subcommand (step 0c) retrains every CLMM part on the HellBridge sensors a mask retains, for masks 300-304 at 50% and 30% loss, and pairs it with the 40-sensor model scored under that mask. The decision rule was fixed in its protocol file before the run. Seed 20270905 at 50% loss gave mean AUC masked/retrained of 0.7607/0.8073 for native TimesNet, 0.7656/0.8037 for the diagonal head and 0.8179/0.8411 for the whitened head, from clean 0.8086, 0.8013 and 0.8610. Three of five masks gained and masks 301 and 304 lost. At 30% loss masked AUC was already within 0.01 of clean. The pre-registered mean of per-mask recovered shares (-2.32 for the whitened head) is invalid because some masks lose almost no AUC. The post-hoc ratio of means is 0.54 for the whitened head and about 1.0 for the others. `retrain-report` pools seeds and keeps both statistics.

Two more seeds (20270913, 20270929) of the retrain check gave, at 50% loss, masked/retrained/clean AUC of 0.7867/0.8631/0.8726 for the whitened head and 0.7434/0.8116/0.8247 for native TimesNet, with 10 of 10 paired masks gaining for both. Most of the HellBridge loss at 50% therefore comes from how the all-sensor model handles missing input, not from the retained sensors. `sensor_set_detector.py` tests an architecture in which a missing sensor is left out of attention instead of filled with zeros. It reports one model under the same masks, the same model fed zeros, and the same recipe retrained on the retained sensors. Unlike the earlier `ObservedAttentionAdapter`, which imputes the missing inputs for TimesNet, the detector itself never sees a missing sensor. Real-data results: seed 20270905 gave AUC 0.459 with no sensor missing, so the v1 detector does not detect damage. See `NEGATIVE_RESULTS.md`.

`recording_leakage.py` checks the HellBridge paper split, whose healthy test windows come from the two healthy training recordings. Each fold trains on one healthy recording and scores its own held-out windows, the other healthy recording and the damaged windows. A local CPU run gave, averaged over both folds, an AUC of 0.713 between new and same healthy sessions for Mahalanobis distance on log band power, with damage AUC 0.803 against same-session healthy windows and 0.630 against the new session, and FPR 0.369 on the new session against 0.088. PCA-SPE on the 40 vertical channels stayed near chance in all groups. A stopped CPU run of the neural detectors gave, for TimesNet, paper-split AUC 0.840 and fold AUCs damage-vs-same/damage-vs-new/new-vs-same of 0.781/0.661/0.752 (train 01) and 0.824/0.767/0.619 (train 02), with FPR on the new session 0.55 and 0.06. CLMM gave paper-split AUC 0.889 for the whitened head and 0.832 for the diagonal head. Fold train 01 gave 0.841/0.713/0.825 and FPR 0.91 on the new session for the whitened head, and 0.782/0.658/0.749 for the diagonal head. CLMM fold train 02 did not run. All are one seed on CPU.

The one-seed matched baselines (seed 20270905, 5 epochs) gave clean HellBridge AUC of 0.809 for TimesNet, 0.783 for TranAD, 0.750 for CNN-AE and 0.52-0.59 for PCA-SPE, LSTM-AE, ModernTCN and ScatterAD, and clean Z24 AUC of 0.84-0.90 for all seven. Training curves show LSTM-AE and ModernTCN barely leave MSE 1 on both bridges, and on Z24 each group gets only one or two optimizer steps per epoch. `energy_floor.py` adds two training-free scores on the same protocol. Log mean energy gave Z24 AUC 0.856 with recall 0.627 at threshold, with the score direction chosen on labelled validation as lower energy for damage. Per-sensor log-energy deviation gave HellBridge AUC 0.778 clean and 0.770 at 50% loss. Model improvements therefore need to beat these floors, and Z24 under this protocol does not separate the baselines.

The PCA-SPE visual report reuses both bridge benchmarks and isolates the mechanics of Z24 rank reversals. It adds a common-versus-independent mask experiment with a shared sensor pool, single-location removals, and waveform and residual attribution for sites 431 and 441.

The Z24 Welch power ablation reuses the original bands, windows, splits and masks. It compares centered spectral shape, absolute log-band power, power level alone and time-domain controls. Matched validation AUC is reported separately from test metrics. See `experiments/pca_sensor_loss_1024/notes.md`.

The Z24 spectral follow-up compares native time-domain inputs against 32 Welch bands between 0.5 and 30 Hz with the same observed-channel PCA-SPE scorer. It retains the original splits and sensor mask schedules, and reports paired AUC differences and changes relative to the clean AUC gap. Real-data results are pending. See `experiments/pca_sensor_loss_1024/notes.md`.

The PCA-SPE follow-up compares zero-filled scoring, projection from observed channels, and healthy-only PCA refitted on each retained subset. It preserves the original two-bridge split and mask schedules, and reports paired AUC changes overall and by damage state. The completed run (30 masks per level) gave Z24 AUC for zero fill, observed projection and refit of 0.8396/0.8329/0.8329 at 10%, 0.8176/0.8056/0.8056 at 30%, 0.7772/0.7614/0.7614 at 50%, 0.6882/0.7286/0.7286 at 70% and 0.5311/0.6611/0.6611 at 90%, from 0.8505 clean. HellBridge gave 0.5826/0.5882/0.5882, 0.5766/0.5929/0.5928, 0.5608/0.5885/0.5885, 0.5294/0.5692/0.5690 and 0.5041/0.5528/0.5530, from 0.5862 clean. On Z24 the refit is below zero fill up to 50% loss, so it is not an upper bound for PCA-SPE. See `experiments/pca_sensor_loss_1024/notes.md`.

The full-response 1,024-point PCA-SPE run evaluates Z24 and HellBridge with thirty nested mask orders at each of 10%, 30%, 50%, 70%, and 90% whole-device loss. A companion diagnostic reconstructs healthy–damage pair rank changes and decomposes alarm changes from saved scores under the frozen and recalibrated thresholds. Commands are in `experiments/pca_sensor_loss_1024/notes.md`.

Saved matched benchmark reports now support reproducible decision-margin and damage-state transition figures, with sampled Z24 time-window scores when available. The plotting module validates its decisions against the saved validation thresholds and metrics before exporting figures and audit CSVs.

The matched audit also supports full-response Z24 inputs, including fixed reference channels. It derives the channel roster from healthy training acquisitions and performs nested whole-position removal on the 18 setup–excitation groups. It logs naturally unavailable axes and realized site and axis loss. The experiment command is in `experiments/matched_resolution_gap/notes.md`.

The manuscript's matched sensor-loss audit now has a three-seed runner for CLMM-Net, the retained baselines and sequential ablations. It defaults to antialiased 128-point windows, with optional native 1,024-point runs. The runner records two validation-threshold policies, clean-to-loss changes, matched model deltas and within-group diagnostics. See `experiments/matched_resolution_gap/notes.md`. Real-data results are pending.

The active model is CLMM–TimesNet with observed-key attention and time–frequency training loss. The target is healthy-only bridge damage detection with clean input and nested random sensor loss of 10%, 30%, and 50%. The experiment uses seed 20270905 on both bridges.

The one-seed code and planned configuration are registered in `experiments/exp001_clmm_timesnet/`. Comparative real-data results remain pending. The older USAD experiments provide historical evidence under distinct score and calibration protocols.

The previous root-level workflows are pinned on `archive/pre-clmm-cleanup`. The manuscript baseline runners are referenced in `docs/en/legacy-workflows.md`.

The separate score-calibration diagnostic now renders two-bridge sensor-loss figures with waveform examples, all-mask metric ranges, score overlap, damage-state recall, and Q90 trade-offs. Run the score-calibration command with mask-aware training, then pass its output to the visualization module.

The HellBridge resolution diagnostic compares 128, 256, and 512 points per 1024-sample source window with identical splits and masks. Results are reported overall and by damage state.

The small TimesNet layer diagnostic reuses one healthy-fit checkpoint per group across native, period-anchored, uniform-period, and untrained cross-prediction scoring. It records activation shifts and renders failure-mode figures for Z24 and HellBridge.

The native-resolution TimesNet diagnostic preserves all 1024 detrended points and logs activation drift and FFT bin changes under sensor loss on both bridges.

The native 1024-point diagnostic now includes a three-branch ablation that isolates sensor dropout and learnable availability embedding under a common observed-channel loss and matched test masks.

The native-signal dataset EDA profiles Z24 by excitation and HellBridge by recording state. It exports waveform, Welch spectrum, surviving sensor-pair visuals, and record-level descriptive statistics without fitting a detector.

The native 1024-point runner now offers an optional fixed activation probe. It reports per-layer AUC and low-FPR recall changes without changing the original TimesNet model.

The CLMM mask-and-pair experiment adds a feature block after TimesBlock 2. It uses exact-mask healthy latent references and observed spectral ratios, with one anomaly score and separate ablations. The runner evaluates both bridges with clean and nested 10/30/50% sensor loss and reports clean-fixed and masked healthy calibration.

The latent ablation separates the effect of an exact-mask healthy center from the effect of an exact-mask scale. It keeps the clean scale for the center-only variant and exports paired comparisons against both latent variants and native TimesNet.

The post-TimesBlock 2 audit compares a healthy-trained residual adapter against the unchanged TimesNet checkpoint on both bridges. It measures changes before and after LayerNorm, reconstruction error by class, paired ranking flips, and the clean identity condition.

The post-block scoring trial keeps the fitted adapter and compares its original reconstruction score with a single score that also reads sensor-level reconstruction gains. Healthy reference masks fit the gain distribution. The existing score direction is shared by all three branches and the clean score is exactly preserved.

The USAD transfer trial uses the EURECOM encoder and two decoders with alternating training. It keeps the CLMM residual adapter on the first encoding and compares native scoring, adapter-only scoring, and the gain-based head under common masks on both bridges. All 1,024 native samples are scored in contiguous 128-point patches by default.

The targeted baseline benchmark reuses the seven source baselines from `codex/mdr-shm-kaggle` on both bridges. It reports fixed clean Q90 calibration, physical single-channel removals, and a cumulative sensor-removal order shared across methods and seeds. The order is estimated from held-out healthy PCA-SPE sensitivity and the curve stops with one channel per group.

The targeted runner saves inference-ready checkpoint weights, fit normalization, calibration and a score round-trip probe per group. It also exports raw and preprocessed examples, split and channel inventories, model geometry, window traces, score overlap inputs, ROC/PR points and confusion counts. The Kaggle cell partitions storage by seed and merges ten completed report shards under a common protocol.

The targeted gain-head runner ports the post-TimesBlock-2 residual adapter and gain head to the existing baseline split, input shapes and single/cumulative sensor masks. It shares a TimesNet backbone and frozen clean calibration across native, adapter-only and gain-head branches. Stored baseline weights and sensor orders may be reused.

The optional CNN-AE 1D baseline ports the official Keras convolutional architecture to multichannel PyTorch tensors. It retains Adam, MSE training and reconstruction MAE scoring. The targeted runner supplies the existing splits, corruption and healthy calibration.

The CNN-AE Kaggle cell checks coverage for each requested seed and displays mean ± sample SD for all reported metrics.

The centered gain-head ablation subtracts the healthy aggregate gain median under the exact evaluation mask and compares against the original gain head, the residual adapter and native TimesNet. It supports reusing the fitted backbone and adapter from the previous CLMM benchmark.

The original gain-head diagnostic reports the pre-centering CLMM model alone at clean and the nearest cumulative 10/30/50% sensor loss. It logs matched-healthy separation at each layer, FFT changes and adapter activation shifts before and after LayerNorm.

The Laplacian score trial compares the original CLMM head, adapter reconstruction, clipped gain, gain variance, and graph energy on the same Z24 and HellBridge test cohorts. It uses seed 20270901 and the nearest cumulative masks at 30% and 50% loss. The graph uses absolute sensor correlations from healthy training data. Exact-mask healthy reference windows center the gain and normalize variance and graph energy. Real-data results for the new head are pending.

The conditional gain pilot compares mask-normalized adapted reconstruction, reconstruction with marginal gain, and reconstruction with gain residualized against the reconstruction error. It uses seed 20270901 on Z24 and HellBridge at clean and the nearest cumulative masks to 30% and 50%. The two gain terms use the same signed gain features and regularized covariance scoring. Head fitting uses healthy reference windows. HellBridge separates 12 of its 20 healthy development windows for head fitting and eight for threshold calibration. The test cohorts and TimesNet checkpoints follow the previous targeted benchmark.

The threshold-mask audit holds the adapted reconstruction score and test cohorts fixed while comparing clean-frozen and mask-specific healthy Q90 thresholds. It uses seed 20270901, one cumulative PCA-sensitivity order and five nested random mask orders at matched 30/50% removal counts per group on both bridges. It also exports raw reconstruction errors, healthy reference scaling, and validation ranks for Z24 record z24_s08_fvt_setup01.

The Z24 01-FVT audit traces the healthy validation record z24_s08_fvt_setup01 under the two prior targeted masks. Full-input reconstruction on all and retained channels isolates score composition. Paired masked reconstruction with the same checkpoint and the adapter off or on isolates the additional effects of input masking and adaptation. The audit exports raw errors and normalized lower-tail scores on validation and uses the unchanged healthy-window reference.

The per-sensor scoring pilot adds a normalize-before-pooling reconstruction head to the threshold-mask audit. It fits healthy log-MSE medians and robust scales independently for observed sensors at each exact mask. Both heads share forward passes, the clean-validation score direction, evaluation cohorts and Q90 policies. The pilot exports paired differences, per-sensor references and a score/rank trace of the healthy Z24 01-FVT record.

The HellBridge-specific spectral pilot returns to the 1024-point P2_NM_Z split with 50 healthy training, 10 healthy reference and 20 healthy calibration windows. It compares native TimesNet, the post-block adapter, the original gain head, two spectrum-only controls, and a combined time/spectral reconstruction head on the historical five nested masks. Clean and exact-mask calibration policies use 5% and 10% nominal healthy rank targets. Shared healthy source recordings limit the interpretation of calibration guarantees.

The HellBridge gain-preserving pilot adds the same observed-spectrum reconstruction term to the original adapter-and-gain score under sensor loss. The new term is gated to zero for complete input. The runner can reuse scores from the native-resolution spectral pilot and compares the complete method with the original gain head and a spectral variant with the same gating. Threshold comparisons use separate healthy validation windows with both clean and matched-mask calibration.

The HellBridge spectral runner now explicitly disables the optional TimesNet layer probe during detector initialization. A synthetic PyTorch smoke test exercised detector initialization, adapter fitting, and spectral scoring with clean and masked windows.

The HellBridge low-FPR pilot compares the original gain head and unbounded spectral addition with signed and positive-only bounded spectral adjustments. Both bounded scores use a fixed 0.25 cap on the original CLMM scale and reuse the stored 1024-point model scores when available. The runner exports paired alarm changes, per-state recall and standardized partial AUC up to 5% FPR. Test ROC thresholds are diagnostic, while operating thresholds are set on healthy validation.

The HellBridge within-window consensus pilot computes band-distribution differences separately in the three Welch segments of each native 1024-point window. It takes each retained sensor's median segment discrepancy before pooling sensors. The comparison holds the reference split, masks, reconstructions and bounded additive score fixed to test whether persistent segment evidence improves recall at low FPR.

The HellBridge residual-whitening pilot replaces pooled reconstruction MSE with healthy cross-sensor-whitened residual energy while retaining the previous gain term. It estimates one regularized residual correlation matrix per mask on 50 masked healthy fit windows. The 10 separate reference windows scale scores and 20 healthy validation windows calibrate the threshold. The diagonal comparator tests whether sensor correlations improve over per-sensor scaling. An archived baseline table records provenance and protocol for each row. The pilot compares paired native 1024-point scores and reports historical baselines with their original protocols. The first Kaggle GPU seed improved HellBridge diagnostic recall at 5% FPR from 0.4016 to 0.4738 under 50% loss, with five nested masks.

The two-bridge whitening pilot holds the head, gain weight, residual shrinkage and native 1024-point backbone configuration fixed. It fits separate parameters on each bridge’s healthy train split. Z24 chooses the shared score tail from labeled clean validation and takes the median score over windows within each record. HellBridge uses the existing upper-tail and healthy calibration protocol. Full paired and archived baseline tables preserve their distinct protocols.

The active comparison uses the retained baseline roster. It reuses archived scores for PCA-SPE, LSTM-AE, TranAD, TimesNet, ModernTCN, ScatterAD, and CNN-AE 1D. Historical results keep their original protocols. USAD is excluded from the reporting roster.

The whitening seed sweep uses the packaged two-bridge pilot with the original hyperparameters and mask IDs 300–304. The ten-seed roster begins at 20270905. Each seed exports paired per-mask measurements for both threshold policies. Results are averaged over masks before aggregation over training seeds. Paired percentile intervals resample seeds on the fixed test split and mask set. Portable completed-seed checkpoints can be merged when their dataset fingerprints and protocol match. Multi-seed real-data results are pending.

The matched three-seed baseline pilot reuses the native whitening split, 1,024-point preprocessing, and masks 300–304 on both bridges. It reports the six neural baselines and a deterministic PCA-SPE run with mask-matched and clean-frozen calibration. Results are pending.

The Kaggle baseline launcher logs training loss at each epoch and saves per-seed training curves. Archived notebook logs support plotting the recorded epochs only.

The one-seed baseline diagnostic repeats the matched protocol and evaluates each training objective on held-out healthy reference windows after every epoch. The alarm calibration and test partitions remain separate.
