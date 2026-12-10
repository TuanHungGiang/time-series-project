# Negative results

Variants that did not meet their stated purpose. Entries are kept, not deleted.

## Whitened residual head as a sensor-loss remedy

- Code: `src/clmm_timesnet/step0_sanity.py` (`whitening`, `report`), commit `98e0cb4`.
- Setup: CLMM diagonal and whitened residual heads, both fitted for the empty mask, masks 300–304, seeds 20270905, 20270913 and 20270929.
- Result: on HellBridge the whitened head led the diagonal head by 0.056 AUC with no sensor missing and by 0.050 at 50% loss. The gap did not grow with loss. On Z24 the two heads differed by at most 0.004.
- Reading: the HellBridge gain is a general scoring difference, not robustness to sensor loss.

## Sensor-set detector with cross-sensor prediction (v1)

- Code: `src/clmm_timesnet/sensor_set_detector.py`, commit `087450c`.
- Setup: HellBridge P2_NM_Z, seed 20270905, masks 300–304. Missing sensors were left out of attention, and each present sensor was predicted from the other present sensors.
- Result: AUC 0.459 with no sensor missing and 0.458 at 50% loss. Native TimesNet gave 0.809 on the same seed.
- Reading: the detector did not separate damage from healthy windows, so the flat AUC under loss carries no robustness evidence. Cross-sensor prediction is the likely cause, since it only reacts to changed relations between sensors. No setting was tuned on test windows afterwards.

## Spectral and transmissibility inputs for cross-session detection on HellBridge

- Code: `src/clmm_timesnet/recording_leakage.py` (`repr_*`, `energy`, `msd_bandpower`), commits `55199ad` and the regime split after it.
- Setup: five HellBridge regimes, two folds each (train on one healthy recording, test on the other), log Welch power in 0.5-30 Hz per sensor as absolute power, window-level shape, or log power relative to the sensor mean at each frequency. PCA-SPE and shrunk Mahalanobis scores, no training beyond fitting.
- Result: pooled over ten folds, damage AUC against the new healthy session was 0.49-0.56 for every input. The relative (transmissibility-like) input reached 0.73 against same-session healthy windows but 0.56 against the new session, separated the two healthy sessions with AUC 0.70, and flagged 43% of new-session windows. Per-sensor energy deviation gave 0.727 on P2_NM_Z and 0.46-0.51 on the other four regimes.
- Reading: cancelling a common excitation spectrum did not make healthy sessions look alike, and the P2_NM_Z energy result does not carry over to the other regimes.

## Multi-condition training on Z24 (replication of the HellBridge multi-session result)

- Code: `src/clmm_timesnet/z24_multi_condition.py`, commit `46d3a18`, run on Kaggle CPU.
- Setup: nine Z24 sensor layouts, each with four healthy records (states 01 and 08, AVT and FVT, with AVT setup k paired to FVT setup 10 - k by channel labels), 36 held-out folds, pools single, multi and cross_only.
- Result: the held-out healthy record stayed almost perfectly separable from the training records for every spectral input and pool (AUC 0.96-1.00), and new-record FPR was 0.78-1.00. Damage AUC against the new record was 0.64/0.67/0.65 (single/multi/cross_only) for the transmissibility-like PCA input and 0.47/0.53/0.51 for band-power Mahalanobis. Time-domain PCA-SPE and the energy scores fell to 0.31-0.40, below chance. By the fixed rule, transmissibility PCA did not replicate and band-power Mahalanobis did, but the latter stayed near chance with FPR 0.78.
- Reading: on Z24, records from different days differ more than damage changes the features, and three training records do not cover that spread. The HellBridge gain from pooling sessions did not carry over in substance.

## Input variants A, B and C for TimesNet under protocol v3

- Code: `src/clmm_timesnet/baselines_v3.py`, commit `9c56c39`, run on Kaggle. TimesNet, bandpass_rms, seed 20270905, 1,000 updates, HellBridge P2_NM_Z (two folds) and Z24.
- Result, HellBridge base/A/B/C/ABC: AUC 0.789/0.750/0.809/0.769/0.780; healthy test versus calibration AUC (drift) 0.835/0.845/0.829/0.748/0.736; held-out healthy loss 0.009/0.045/0.009/0.016/0.009; new-session FPR 0.23/0.25/0.17/0.23/0.10. Z24 base/B/C/BC: AUC 0.632/0.724/0.538/0.536, recall 0.05/0.06/0.26/0.02.
- Run-to-run spread: the same base configuration gave HellBridge 0.796 and Z24 0.690 in the earlier run (commit `bef9d70`), so differences of about 0.02 on HellBridge and 0.06 on Z24 are within run-to-run variation.
- Reading: overlapping training windows (A) lowered AUC and raised held-out healthy loss. Resampling (C, BC, ABC) reduced HellBridge drift but lowered AUC and fell to chance on Z24. Augmentation (B) was above base on both bridges, but its healthy-only criteria (drift, held-out loss) did not change, so it is not adopted from these results. DS5 stayed at chance for every variant.

## Session-invariant TimesNet training on HellBridge

- Code: `src/clmm_timesnet/session_invariant.py`, commit `751853d` (protocol `docs/en/protocol_session_invariant.md` with amendment 1: 64-window batches, fp16), Kaggle, seed 20270905, ten folds holding out one healthy recording each.
- Result, mean over ten folds, single/pooled/invariant: damage AUC against the new session 0.567/0.514/0.529, drift AUC 0.498/0.576/0.555, new-session FPR 0.065/0.043/0.032, recall 0.122/0.038/0.018. Session classifier accuracy in `invariant` was 0.125 against chance 0.111, so the encoder did drop session identity. Decision rule: primary FAIL (drift 0.576 -> 0.555, needed <= 0.476), secondary FAIL. Verdict: no improvement.
- Post hoc, P2_NM_Z folds only: damage AUC 0.718/0.462/0.517 and drift AUC 0.802/0.717/0.608. The four SM regimes stayed near chance for every arm (damage AUC 0.45-0.61), as with every earlier input on them.
- Reading: pooling nine sessions lowered P2_NM_Z damage AUC from 0.72 to 0.46, and removing session identity did not bring it back. On HellBridge every damage state is also a separate recording, so a model that learns to ignore differences between sessions also learns to ignore much of the damage.

## Modal features with outlier analysis on HellBridge

- Code: `src/clmm_timesnet/modal_outlier.py`, commit `528d339` (protocol `docs/en/protocol_modal_outlier.md`), Kaggle CPU, deterministic, the ten folds of the session-invariant check.
- Features: frequency domain decomposition per 1,024-point window (seven 256-point segments), frequency centroid and normalised real mode shape at eight healthy reference peaks; Mahalanobis distance with Ledoit-Wolf shrinkage, optionally after PCA removal of benign variation.
- Result, mean over ten folds: damage AUC against the new session 0.504 (single_maha), 0.505 (frequencies only), 0.505 (shapes only), 0.539 (pooled), 0.542 (pooled with PCA removal); drift AUC 0.683 for single_maha. P2_NM_Z folds: single_maha 0.679 against the new session but 0.892 against same-session healthy windows, with drift 0.852. Decision rule: 0.504 < 0.617 and 0.679 < 0.718, so no improvement over TimesNet single (0.567 and 0.718).
- Observations: reference peaks differ between the two folds of a regime (P2_NM_Z: 3.12/6.64/9.38/12.11 Hz against 2.73/6.64/9.77/12.50 Hz), and in four of five regimes the fold that trains on UDS 02 and tests on UDS 01 gives the lower damage AUC (several below 0.5).
- Reading: the difference between the two healthy recordings of a regime is larger than the damage effect even in modal frequencies and shapes, so on HellBridge it is not only an excitation-level effect. Shaker-driven operating deflection shapes may depend on the excitation, and the damaged recordings may be closer in time or set-up to one healthy recording than to the other; this needs the recording metadata to check.
- Post hoc, recording metadata (h5 group attributes, read after the result): every UDS 02 recording was made on 2020-09-22, before any damage state, with a train passing; UDS 01 was recorded on the same day as damage states (P1 on 2020-09-23 with DS1-4, P2 on 2020-09-27 with DS1 and DS5-8). DS2-4 of P2 were recorded on 2020-09-28 at 19-22 C, against 10-15 C for every healthy recording. The file has acceleration and strain only, no shaker force. The damaged recordings are closer in date to UDS 01, so the proximity explanation above is refuted. Splitting the per-state AUCs of this run by metadata (descriptive; 80 non-independent values per arm): the fold direction effect is strongest for the pooled arms (0.61 when testing on UDS 02 against 0.47 when testing on UDS 01) and reverses between regimes for single_maha (P2_NM_Z 0.58/0.78, P2_SM_Z 0.61/0.34); same day as the training or new recording changes AUC by 0.01-0.06 with no consistent sign; damaged recordings with a passing train get lower AUC (single_maha 0.44 against 0.54); a larger temperature difference from the training recording goes with lower AUC (Spearman rho -0.26 to -0.30). Train passing and temperature are confounded with regime and day, and no single variable explains the asymmetry. Healthy only: single_maha flags 10-25% of new-session windows at a 5% calibration threshold (drift AUC 0.63-0.74), the pooled arms 4-7%.

## Auxiliary sensor classification with nearest-neighbour scoring on HellBridge

- Code: `src/clmm_timesnet/aux_knn.py`, commit `aa538aa` (protocol `docs/en/protocol_aux_knn.md` with amendment 1: CUDA), Kaggle two T4, seed 20270905, the ten folds of the session-invariant check.
- Method: the anomalous-sound-detection recipe. A small CNN on single-channel Welch log spectra (0.5-30 Hz, level removed) classifies (regime, sensor) with a fixed AdaCos head on the nine other healthy recordings; a window is scored by cosine kNN (k = 1) to the fit embeddings of the sibling recording, averaged over the 40 channels.
- Result, mean over ten folds, aux_knn/aux_center/aux_knn_single/spec_knn: damage AUC against the new session 0.456/0.447/0.430/0.519, against same-session healthy 0.575/0.598/0.590/0.446; drift AUC 0.644/0.691/0.732/0.453; new-session FPR 0.160/0.195/0.248/0.072. P2_NM_Z: 0.597/0.608/0.605/0.589 against the new session and 0.914/0.939/0.974/0.880 against same-session healthy. Decision rule: 0.456 < 0.617 and 0.597 < 0.718, no improvement.
- Sensor-classification accuracy (healthy only) was 0.16 on calibration windows and 0.11 on the new session averaged over regimes, 0.60 and 0.48 on P2_NM_Z: under the sine sweep a single-channel spectrum hardly identifies its sensor, so the auxiliary task was not learned there.
- Reading: the learned embeddings separate the two healthy recordings more than the raw spectra do (drift 0.64-0.73 against 0.45), and on the four P1 folds they rank the new healthy recording above the damaged ones (AUC 0.15-0.41). The untrained spectral kNN keeps the new-session false-alarm rate near the nominal 5% (0.072) but does not detect damage (0.519). The meta-label recipe does not transfer when the meta-label cannot be learned from one channel and the only healthy references of the regime come from one session.

## TimesNet with nearest-neighbour scoring and score fusion on HellBridge

- Code: `src/clmm_timesnet/timesnet_plus.py`, commit `96a9cab` (protocol `docs/en/protocol_timesnet_plus.md`), Kaggle two T4, seed 20270905, 64-window batches with fp16, ten folds of `multi_session.py`.
- Result, mean over ten folds, single_mse/single_knn/pooled_knn/trans_pca/fusion: damage AUC against the new session 0.556/0.489/0.499/0.654/0.647, against same-session healthy 0.491/0.413/0.411/0.683/0.624; drift AUC 0.488/0.488/0.463/0.587/0.562; new-session FPR 0.098/0.170/0.117/0.165/0.187; recall 0.129/0.179/0.124/0.339/0.355. P2_NM_Z: 0.700/0.581/0.636/0.692/0.685. Decision rule: fusion 0.647 < 0.684 (better component 0.654 + 0.03) and 0.685 < 0.718, no improvement. kNN on TimesNet embeddings was below reconstruction MSE, single and pooled.
- Reading: averaging the two standardised scores diluted the transmissibility score with a weaker one. Pooled transmissibility PCA-SPE alone reproduced its earlier CPU result (0.654, deterministic) and was above TimesNet reconstruction in nine of ten folds (0.54-0.80 against 0.46-0.71), with damage AUC 0.93 for DS2, 0.80 for DS8 and 0.74 for DS1 but 0.45-0.57 for DS4-DS7. This was not the primary arm of any locked rule on HellBridge, so it is recorded as an observation; on Z24 the same input gave 0.64-0.67 against the new record (`z24_multi_condition.py`).

## TimesNet with re-injected sensor levels and sensor attention on HellBridge

- Code: `src/clmm_timesnet/timesnet_blocks.py`, commit `e453e66` (protocol `docs/en/protocol_timesnet_blocks.md`), Kaggle two T4, seed 20270905, 1,000 updates of 64 windows with fp16, ten folds of `multi_session.py`.
- Method: block 1 (`destat`) feeds the relative log standard deviation of each sensor, removed by TimesNet's per-window normalisation, back into every layer by FiLM; block 2 (`itrans`) adds one iTransformer layer over the 40 sensor tokens as a residual to the normalised input. Both start as the identity.
- Result, mean over ten folds, base/destat/itrans/both/both_pooled: damage AUC against the new session 0.570/0.559/0.556/0.544/0.534, against same-session healthy 0.487/0.522/0.455/0.457/0.367; drift AUC 0.477/0.495/0.469/0.494/0.400; new-session FPR 0.062/0.073/0.127/0.115/0.022; final held-out healthy loss 0.165/0.177/0.179/0.211/0.073. P2_NM_Z: 0.714/0.705/0.679/0.646/0.471 against the new session and 0.919/0.948/0.772/0.764/0.492 against same-session healthy. Decision rule: both 0.544 < 0.600 (base 0.570 + 0.03) and 0.646 < 0.718, no improvement. Every block lowered the mean.
- Reading: re-injecting sensor levels raised the same-session AUC on P2_NM_Z (0.948 against 0.919) but not the new-session AUC, so the inter-sensor level a network learns from one healthy session is mostly specific to that session. Sensor attention raised held-out healthy loss and doubled the false-alarm rate on both healthy groups (0.13 against 0.06), a sign that the extra 67 thousand parameters fit the sibling recording's fit windows rather than generalising. Pooling nine recordings again lowered P2_NM_Z (0.47), as in the session-invariant check. The base rerun gave 0.570 against 0.556 and 0.567 in earlier runs of the same configuration. The advantage of pooled transmissibility PCA-SPE (0.654) therefore does not come from seeing inter-sensor levels alone and is not recovered by giving them to TimesNet trained on one session.

## Detector ladder on the 75-channel relative spectrum of HellBridge

- Code: `src/clmm_timesnet/spectral_ladder.py`, commit `88b376e` (protocol `docs/en/protocol_spectral_ladder.md` with amendment 1: cross-sensor ridge on CPU after a CUDA error), Kaggle, ten folds, pooled fit on nine healthy recordings, 75 channels.
- Result, mean over ten folds, pca/msd/knn/mlp_ae/ridge_xs/pca_excite/pca_excite_as: damage AUC against the new session 0.735/0.734/0.697/0.731/0.761/0.641/0.637; recall at 10% false alarms 0.398/0.397/0.342/0.422/0.453/0.234/0.299; drift AUC 0.579/0.581/0.612/0.639/0.642/0.496/0.485. Rule: no arm is a candidate. ridge_xs was +0.026 (95% bootstrap interval -0.027 to +0.083, above pca in 6/10 folds), mlp_ae -0.004 (6/10), msd -0.001, knn -0.038, the excitation masks -0.095 and -0.098. `pca` reproduced 0.735.
- Reading: the cross-sensor ridge (reference without the target sensor) gained where the held-out recording is UDS 02 (mean 0.876 against 0.778 for pca) and lost where it is UDS 01 (0.645 against 0.692), with drift AUC 0.88-0.94 on the three SM folds held out at UDS 01. It reacts to the difference between the two healthy recordings more than PCA does. Each regime's UDS 02 was recorded on 2020-09-22, before any damage state, and UDS 01 on a damage day, so the gain on the UDS 02 folds may partly reflect the measurement date rather than damage; this cannot be separated on HellBridge. The response-based excitation mask kept a median of 9 of 75 bins (about 25 on P2_NM_Z) and removed useful information; the shaker-based oracle did no better, so weighting by excitation in this form does not help. The MLP autoencoder raised P1 and lowered P2. By the protocol, the evidence for a deep model on this representation is weak.

## Cross-sensor ridge and stability weighting on Z24 (protocol v3.1)

- Code: `src/clmm_timesnet/z24_v31.py`, commit `3ff50c5` (protocol `docs/en/protocol_v3_1.md`), Kaggle, five reference channels R1V, R2V, R2L, R2T, R3V, 36 folds (each healthy record held out, the other 17 of its excitation pooled).
- Result, mean over 36 folds, pca/ridge_xs/ridge_stab/tn_single/tn_pooled: damage AUC against the held-out record 0.904/0.833/0.838/0.673/0.797; recall at 10% false alarms 0.783/0.689/0.693/0.350/0.555; two-sided healthy separation 0.629/0.730/0.721/0.775/0.622; leave-one-record-out record AUC 0.960/0.863/0.871/0.788/0.882. AVT/FVT: pca 0.816/0.992, ridge_xs 0.709/0.957.
- Rule 1 (primary) fails: ridge_xs is 0.071 below pca (95% interval -0.122 to -0.025, higher in 9 of 36 folds) and separates the healthy records more (0.730 against 0.629). Rule 2 fails: stability weights changed almost nothing (0.838). Rule 3 passes: pca is 0.107 above the better TimesNet (tn_pooled), repeating the HellBridge ordering; this is a repetition, not an independent confirmation, because the relative-spectrum input had been run on Z24 before.
- Reading: on both bridges the cross-sensor ridge reacts to differences between healthy records more than PCA on the same representation; on Z24 this costs detection. The HellBridge companion run reproduced pca 0.735 and ridge_xs 0.761, and ridge_stab gave 0.760. Weighting by between-record stability of the ridge errors does not remove that sensitivity. Cross-sensor prediction, linear or with stability weights, is not pursued as the basis of a new model.

## Residual band attention on the cross-spectral PCA (Z24 AVT and HellBridge)

Commit bd3d786 (protocol 0b29f29), one seed. A Transformer layer over 15 frequency bands predicted a bounded correction
(at most 0.35 times the healthy residual RMS, initialised to zero) to the PCA reconstruction of relative power plus
complex coherency of fixed channel pairs (Z24: 10 pairs of the five reference channels; HellBridge: 17 co-located AG
`y`-`z` pairs). Its scores equalled those of the same PCA without the correction to four decimals in every fold
(Z24 AVT 0.8721, HellBridge 0.7582), although 36 of 36 Z24 folds and 5 of 10 HellBridge folds chose a trained epoch.
The PCA residual is uncorrelated with the PCA projection on the fit windows, so a correction predicted from the
projection can only use nonlinear dependence, and here there was none worth using. The attention block is rejected.

The matched PCA control itself, relative power plus complex coherency, against relative power alone: Z24 AVT +0.056
(16/18 folds, recall at 10% false alarms +0.126, two-sided separation +0.037), HellBridge +0.023 (8/10 folds, recall
+0.010, separation -0.030). By the margin of the cross-spectral protocol (f5111da, +0.03 on each bridge) it passes on
Z24 AVT only. On HellBridge the gain comes from P2_NM_Z (0.875 to 0.958) and recall at 10% false alarms fell in all
four P1 folds. Protocol 0b29f29 had relaxed the success rule to any positive gain on both bridges; that rule is not used
for a conclusion here. The script stopped after printing its tables (column `delta_auc` renamed `delta_auc_new`).

## Tiếng Việt

Các biến thể không đạt mục tiêu đã nêu. Giữ lại, không xóa.

**Đầu whitening như cách chịu mất sensor** (commit `98e0cb4`, 3 seed, mask 300–304). Trên HellBridge, whitening hơn đầu đường chéo 0,056 AUC khi đủ sensor và 0,050 khi mất 50%. Khoảng cách không tăng khi mất nhiều hơn. Trên Z24 hai đầu chênh nhau tối đa 0,004. Lợi thế trên HellBridge là khác biệt chung về cách chấm điểm, không phải khả năng chịu mất sensor.

**Detector sensor-set dự đoán chéo (v1)** (commit `087450c`, seed 20270905, mask 300–304). AUC 0,459 khi đủ sensor và 0,458 khi mất 50%, trong khi TimesNet cùng seed đạt 0,809. Detector không phân biệt được damage và healthy, nên AUC phẳng không chứng minh được độ bền. Nguyên nhân có thể là dự đoán chéo chỉ phản ứng khi quan hệ giữa các sensor thay đổi. Không chỉnh tham số nào theo cửa sổ test sau đó.

**Biểu diễn phổ và transmissibility để phát hiện trên buổi đo mới** (5 regime HellBridge, mỗi regime 2 fold). Gộp 10 fold, AUC damage so với buổi healthy mới chỉ 0,49–0,56 với mọi biểu diễn. Biểu diễn tương đối giữa các sensor đạt 0,73 khi so với healthy cùng buổi nhưng 0,56 với buổi mới, vẫn tách hai buổi healthy với AUC 0,70 và báo nhầm 43% cửa sổ buổi mới. Độ lệch năng lượng theo sensor đạt 0,727 ở P2_NM_Z nhưng chỉ 0,46–0,51 ở bốn regime còn lại. Triệt tiêu phổ kích thích chung không làm các buổi healthy giống nhau hơn.

**Huấn luyện nhiều điều kiện trên Z24** (lặp lại kết quả HellBridge, commit `46d3a18`, 36 fold). Record healthy giữ lại vẫn gần như tách được hoàn toàn khỏi record huấn luyện (AUC 0,96–1,00) với mọi biểu diễn phổ và mọi cách gộp, FPR trên record mới 0,78–1,00. AUC damage so với record mới: transmissibility PCA 0,64/0,67/0,65, MSD dải tần 0,47/0,53/0,51 (single/multi/cross_only). PCA miền thời gian và năng lượng xuống 0,31–0,40, dưới mức ngẫu nhiên. Theo luật đặt trước, transmissibility không lặp lại, MSD dải tần lặp lại nhưng vẫn gần ngẫu nhiên với FPR 0,78. Trên Z24, khác biệt giữa các ngày đo lớn hơn tác động của hư hỏng lên đặc trưng.

**Biến thể đầu vào A, B, C cho TimesNet theo protocol v3** (commit `9c56c39`, bandpass_rms, 1 seed). HellBridge base/A/B/C/ABC: AUC 0,789/0,750/0,809/0,769/0,780; AUC trôi healthy test so với calibration 0,835/0,845/0,829/0,748/0,736; loss healthy giữ lại 0,009/0,045/0,009/0,016/0,009. Z24 base/B/C/BC: AUC 0,632/0,724/0,538/0,536, recall tối đa 0,26. Cùng cấu hình base, lần chạy trước cho 0,796 (HellBridge) và 0,690 (Z24), nên chênh lệch khoảng 0,02 trên HellBridge và 0,06 trên Z24 nằm trong dao động giữa các lần chạy. Cửa sổ chồng nhau (A) làm AUC giảm và loss healthy giữ lại tăng. Lấy mẫu lại (C) giảm trôi trên HellBridge nhưng giảm AUC và về mức ngẫu nhiên trên Z24. Tăng cường (B) cao hơn base trên cả hai cầu nhưng các tiêu chí chỉ dùng healthy không đổi, nên chưa được chọn từ kết quả này. DS5 vẫn ở mức ngẫu nhiên với mọi biến thể.

**Huấn luyện TimesNet bất biến theo buổi đo trên HellBridge** (commit `751853d`, sửa đổi 1: batch 64, fp16; 10 fold, 1 seed). Trung bình 10 fold single/pooled/invariant: AUC hư hỏng so với buổi mới 0,567/0,514/0,529; AUC trôi 0,498/0,576/0,555; FPR buổi mới 0,065/0,043/0,032. Độ chính xác bộ phân loại buổi đo 0,125 so với mức đoán bừa 0,111, tức encoder đã bỏ được thông tin buổi đo. Luật quyết định: chính và phụ đều không đạt, kết luận không cải tiến. Phân tích sau (chỉ P2_NM_Z): AUC hư hỏng 0,718/0,462/0,517, AUC trôi 0,802/0,717/0,608; bốn regime SM gần mức ngẫu nhiên với mọi nhánh. Gộp 9 buổi làm AUC của P2_NM_Z giảm từ 0,72 xuống 0,46, và bỏ thông tin buổi đo không khôi phục được. Trên HellBridge mỗi trạng thái hư hỏng cũng là một recording riêng, nên model học cách bỏ qua khác biệt giữa các buổi cũng bỏ qua phần lớn hư hỏng.

**Đặc trưng dao động riêng với phân tích ngoại lai trên HellBridge** (commit `528d339`, kết quả xác định, 10 fold). AUC hư hỏng so với buổi mới, trung bình 10 fold: 0,504 (single_maha), 0,505 (chỉ tần số), 0,505 (chỉ dạng dao động), 0,539 (pooled), 0,542 (pooled bỏ thành phần chính); AUC trôi 0,683. Trên P2_NM_Z: 0,679 so với buổi mới nhưng 0,892 so với healthy cùng buổi, trôi 0,852. Luật quyết định không đạt (0,504 < 0,617; 0,679 < 0,718). Đỉnh tham chiếu khác nhau giữa hai fold của cùng regime, và ở 4/5 regime fold train trên UDS 02, test trên UDS 01 cho AUC thấp hơn (nhiều fold dưới 0,5). Khác biệt giữa hai recording healthy lớn hơn tác động của hư hỏng ngay cả với tần số và dạng dao động, nên không chỉ do mức kích thích. Có thể dạng dao động cưỡng bức phụ thuộc kích thích, hoặc các recording hư hỏng gần về thời gian hay cách lắp đặt với một recording healthy hơn; cần metadata để kiểm tra.

*Phân tích sau theo metadata* (đọc thuộc tính trong file h5 sau khi có kết quả). Mọi UDS 02 được ghi ngày 22/9/2020, trước mọi trạng thái hư hỏng, và đều có tàu chạy qua. UDS 01 được ghi cùng ngày với một phần các trạng thái hư hỏng. DS2–4 của P2 được ghi ngày 28/9 ở 19–22 °C, trong khi mọi recording healthy ở 10–15 °C. File chỉ có gia tốc và biến dạng, không có lực máy rung. Các recording hư hỏng gần UDS 01 hơn về ngày, nên giả thuyết "gần UDS 02 hơn" bị bác bỏ. Tách AUC theo trạng thái (chỉ mô tả, 80 giá trị không độc lập mỗi nhánh): chênh lệch theo chiều fold rõ nhất ở nhánh pooled (0,61 khi test trên UDS 02, 0,47 khi test trên UDS 01) và đổi chiều giữa các regime ở single_maha; cùng ngày với recording train hay recording mới chỉ đổi AUC 0,01–0,06, không cùng dấu; recording hư hỏng có tàu chạy qua có AUC thấp hơn (0,44 so với 0,54); chênh nhiệt độ lớn hơn đi kèm AUC thấp hơn (rho −0,26 đến −0,30). Tàu và nhiệt độ lẫn với regime và ngày đo, không biến nào một mình giải thích được sự bất đối xứng. Chỉ dùng healthy: single_maha báo nhầm 10–25% cửa sổ buổi mới ở ngưỡng 5%, nhánh pooled 4–7%.

**Phân loại sensor phụ với chấm điểm kNN trên HellBridge** (commit `aa538aa`, sửa đổi 1: CUDA, 10 fold). Cách làm của DCASE: CNN nhỏ trên phổ
Welch từng kênh phân loại cặp (regime, sensor) bằng đầu AdaCos cố định, train trên chín recording healthy; điểm cửa sổ là khoảng cách cosine
kNN tới embedding của recording healthy còn lại, trung bình 40 kênh. Trung bình 10 fold aux_knn/aux_center/aux_knn_single/spec_knn: AUC hư hỏng
so với buổi mới 0,456/0,447/0,430/0,519; so với healthy cùng buổi 0,575/0,598/0,590/0,446; AUC trôi 0,644/0,691/0,732/0,453; FPR buổi mới
0,160/0,195/0,248/0,072. P2_NM_Z: 0,597 so với buổi mới nhưng 0,914 so với healthy cùng buổi. Luật quyết định không đạt (0,456 < 0,617;
0,597 < 0,718). Độ chính xác đoán sensor chỉ 0,16 (calibration) và 0,11 (buổi mới), 0,60 và 0,48 ở P2_NM_Z: với kích thích quét sin, phổ một
kênh gần như không cho biết sensor nào, nên nhiệm vụ phụ không học được. Embedding học được còn tách hai recording healthy mạnh hơn phổ gốc (trôi
0,64–0,73 so với 0,45), và ở 4 fold P1 xếp recording healthy mới cao hơn recording hư hỏng (AUC 0,15–0,41). kNN trên phổ không train giữ FPR buổi
mới gần mức 5% danh định (0,072) nhưng không phát hiện được hư hỏng (0,519).

**TimesNet với chấm điểm kNN và gộp điểm trên HellBridge** (commit `96a9cab`, 10 fold, 1 seed). Trung bình 10 fold single_mse/single_knn/
pooled_knn/trans_pca/fusion: AUC hư hỏng so với buổi mới 0,556/0,489/0,499/0,654/0,647; so với healthy cùng buổi 0,491/0,413/0,411/0,683/0,624;
FPR buổi mới 0,098/0,170/0,117/0,165/0,187; recall 0,129/0,179/0,124/0,339/0,355. P2_NM_Z: 0,700/0,581/0,636/0,692/0,685. Luật quyết định không
đạt (0,647 < 0,684; 0,685 < 0,718). kNN trên embedding TimesNet kém hơn MSE tái tạo. Lấy trung bình hai điểm làm loãng điểm transmissibility bằng
một điểm yếu hơn. Riêng PCA transmissibility gộp 9 recording lặp lại đúng kết quả CPU trước (0,654, xác định) và cao hơn TimesNet ở 9/10 fold
(0,54–0,80 so với 0,46–0,71); DS2 0,93, DS8 0,80, DS1 0,74 nhưng DS4–DS7 chỉ 0,45–0,57. Đây không phải nhánh chính của luật nào trên HellBridge
nên chỉ ghi là quan sát; trên Z24 cùng đầu vào cho 0,64–0,67 so với record mới.

**TimesNet với mức sensor đưa lại và attention giữa sensor trên HellBridge** (commit `e453e66`, 10 fold, 1 seed). Trung bình 10 fold
base/destat/itrans/both/both_pooled: AUC hư hỏng so với buổi mới 0,570/0,559/0,556/0,544/0,534; so với healthy cùng buổi 0,487/0,522/0,455/0,457/0,367;
AUC trôi 0,477/0,495/0,469/0,494/0,400; FPR buổi mới 0,062/0,073/0,127/0,115/0,022. P2_NM_Z: 0,714/0,705/0,679/0,646/0,471. Luật quyết định không đạt
(0,544 < 0,600; 0,646 < 0,718); khối nào cũng làm trung bình giảm. Đưa lại mức sensor làm AUC cùng buổi trên P2_NM_Z tăng (0,948 so với 0,919) nhưng
không tăng AUC so với buổi mới, nên mức năng lượng giữa các sensor mà mạng học từ một buổi chủ yếu là đặc trưng của buổi đó. Attention giữa sensor làm
loss healthy giữ lại tăng và FPR trên cả hai nhóm healthy tăng gấp đôi (0,13 so với 0,06). Gộp 9 recording lại làm P2_NM_Z giảm (0,47). Base chạy lại
cho 0,570, so với 0,556 và 0,567 ở các lần trước. Lợi thế của PCA transmissibility gộp (0,654) không đến từ riêng việc thấy mức giữa các sensor.

**Bậc thang detector trên phổ tương đối 75 kênh HellBridge** (commit `88b376e`, sửa đổi 1: ridge chạy CPU; 10 fold, fit gộp 9 recording). Trung bình 10 fold
pca/msd/knn/mlp_ae/ridge_xs/pca_excite/pca_excite_as: AUC hư hỏng so với buổi mới 0,735/0,734/0,697/0,731/0,761/0,641/0,637; recall tại FPR 10%
0,398/0,397/0,342/0,422/0,453/0,234/0,299; AUC trôi 0,579/0,581/0,612/0,639/0,642/0,496/0,485. Không nhánh nào là ứng viên: ridge_xs +0,026 (khoảng tin
cậy bootstrap −0,027 đến +0,083, hơn pca 6/10 fold), mlp_ae −0,004, mặt nạ kích thích −0,10. Ridge dự đoán chéo thắng khi recording giữ lại là UDS 02
(0,876 so với 0,778) và thua khi là UDS 01 (0,645 so với 0,692, AUC trôi 0,88–0,94 ở ba fold SM), tức nhạy với khác biệt giữa hai buổi healthy hơn PCA.
UDS 02 đo ngày 2020-09-22 trước mọi trạng thái hư hỏng, UDS 01 đo vào ngày hư hỏng, nên phần lợi ở fold UDS 02 có thể một phần do ngày đo; trên HellBridge
không tách được. Mặt nạ kích thích chỉ giữ trung vị 9/75 bin và làm mất thông tin; bản dùng `AS` cũng không hơn. Theo protocol, bằng chứng cho model học sâu
trên biểu diễn này còn yếu.

**Ridge dự đoán chéo và trọng số ổn định trên Z24 (protocol v3.1)** (commit `3ff50c5`, 5 kênh tham chiếu R1V, R2V, R2L, R2T, R3V, 36 fold). Trung bình
pca/ridge_xs/ridge_stab/tn_single/tn_pooled: AUC hư hỏng so với record giữ lại 0,904/0,833/0,838/0,673/0,797; recall tại FPR 10% 0,783/0,689/0,693/0,350/0,555;
độ tách healthy hai phía 0,629/0,730/0,721/0,775/0,622; AUC mức record 0,960/0,863/0,871/0,788/0,882. Luật 1 không đạt: ridge_xs thấp hơn pca 0,071
(khoảng tin cậy −0,122 đến −0,025, chỉ hơn 9/36 fold) và tách các record healthy mạnh hơn. Luật 2 không đạt: trọng số ổn định gần như không đổi gì
(0,838). Luật 3 đạt: pca cao hơn TimesNet tốt hơn 0,107, lặp lại thứ tự của HellBridge (lặp lại, không phải xác nhận độc lập). Trên cả hai cầu, ridge nhạy
với khác biệt giữa các record healthy hơn PCA trên cùng biểu diễn; không dùng dự đoán chéo làm nền cho model mới.

**Attention dư theo dải trên PCA phổ chéo (Z24 AVT và HellBridge)** (commit `bd3d786`, protocol `0b29f29`, 1 seed). Một lớp Transformer trên 15 dải
dự đoán phần hiệu chỉnh bị chặn (tối đa 0,35 lần RMS phần dư healthy, khởi tạo 0) cho tái tạo PCA của công suất tương đối cộng coherency phức theo cặp
cố định. Điểm trùng với PCA không hiệu chỉnh đến 4 chữ số ở mọi fold (Z24 AVT 0,8721, HellBridge 0,7582), dù 36/36 fold Z24 và 5/10 fold HellBridge chọn
epoch đã huấn luyện. Phần dư PCA không tương quan với hình chiếu trên cửa sổ fit, nên hiệu chỉnh từ hình chiếu chỉ dùng được phụ thuộc phi tuyến, và ở đây
không có. Bỏ khối attention. Bản thân đối chứng PCA (công suất tương đối + coherency phức) so với chỉ công suất tương đối: Z24 AVT +0,056 (16/18 fold,
recall tại FPR 10% +0,126, độ tách +0,037), HellBridge +0,023 (8/10 fold, recall +0,010, độ tách −0,030); theo ngưỡng +0,03 của protocol `f5111da` chỉ
đạt trên Z24 AVT. Trên HellBridge phần tăng đến từ P2_NM_Z (0,875 lên 0,958), recall tại FPR 10% giảm ở cả bốn fold P1. Protocol `0b29f29` đã nới luật
thành "tăng dương trên cả hai cầu"; không dùng luật đó để kết luận.

## EADP baselines: Z24 threshold transfer and ScatterAD early stopping

- Code: `src/clmm_timesnet/baselines_eadp.py`, commit `553dec4`; protocol `docs/en/protocol_baselines_eadp.md`.
- Setup: seven baselines, common preprocessing, EADP partition, seeds 20270905/20270913/20270929.
- Result: on Z24 all seven models have damage recall about 0 and BA 0.49-0.54 at the Q95 threshold of calibration setups 6-7, although AUROC is 0.67-0.75; the state 08 alarm rate is 0. ScatterAD's checkpoint score was lowest after epoch 1 in all six runs, so it was always restored to epoch 1 (AUROC 0.687 on both bridges).
- Reading: healthy setups 6-7 score higher than damage windows of other setups, so a threshold calibrated on two setups does not transfer across Z24 setups. Early stopping on ScatterAD's own anomaly score is not a usable criterion. Neither is changed after the fact.
- Tiếng Việt: trên Z24 cả 7 model có recall gần 0 và BA 0,49-0,54 tại ngưỡng Q95 lấy từ setup 6-7, dù AUROC 0,67-0,75; ngưỡng không chuyển được giữa các setup. ScatterAD luôn dừng ở epoch 1 vì điểm bất thường trên cửa sổ chọn epoch tăng sau epoch 1; tiêu chí dừng sớm này không dùng được cho ScatterAD. Không sửa lại sau khi xem kết quả.

## Pair features and spectral autoencoder on the EADP partition

- Code: `src/clmm_timesnet/eadp_split.py`, commit `4602ebf`; protocol `docs/en/protocol_eadp_split.md`.
- Result: Z24 AUROC pca_relative 0.720, pca_pairs 0.499 (difference -0.221, interval -0.259 to -0.183), spectral autoencoder 0.444 (-0.056 against pca_pairs); BA 0.538/0.484/0.482. HellBridge AUROC 1.000 for all three arms, so it cannot rank them. Rule 2 (pairs over relative) and rule 3 (autoencoder non-inferior) fail.
- Reading: the pair-feature gain seen with held-out healthy sessions (0.8716 against 0.8161 on Z24 AVT) does not carry over when the fit, calibration and test healthy data are different setups of state 01. On HellBridge the healthy test windows are the tail of the fit recordings, while each damage state is a separate recording, so the spectral detectors separate recordings perfectly.
- Tiếng Việt: đặc trưng cặp và autoencoder phổ thua PCA phổ tương đối trên Z24 (0,499 và 0,444 so với 0,720); luật 2 và 3 không đạt. HellBridge đạt AUROC 1,0 cho cả ba nhánh vì healthy test là đoạn cuối của chính các recording dùng để fit, còn mỗi trạng thái hư hỏng là một recording riêng, nên cách chia này không phân biệt được các detector phổ.

## TimesNet on the EADP partition: longer budget and whitened per-channel score

- Code: `src/clmm_timesnet/timesnet_eadp.py`, commit `1f2650c`; protocol `docs/en/protocol_timesnet_eadp.md`.
- Setup: TimesNet, common preprocessing, EADP partition, seeds 20270905/20270913/20270929; arms base (50 epochs), long (200 epochs, same early stopping), whiten (Mahalanobis of log per-channel MSE, Ledoit-Wolf on checkpoint windows), long_whiten.
- Result: Z24 seed-mean AUROC 0.714 / 0.703 / 0.622 / 0.598 (per seed: base 0.703/0.723/0.716, long 0.652/0.722/0.736, whiten 0.607/0.627/0.631); HellBridge 0.932 / 0.901 / 0.944 / 0.918; Z24 BA 0.51-0.53 for every arm. No arm passes the rule.
- Reading: a lower checkpoint loss (setup 5) after longer training did not give better damage ranking on Z24 and made one HellBridge seed worse (BA 0.51), so checkpoint loss on one healthy setup is a weak model-selection signal here. Whitening per-channel errors on setup 5 helps HellBridge in every seed but lowers Z24 AUROC by 0.09: the channel error covariance of one Z24 setup does not hold for the others.
- Tiếng Việt: không nhánh nào đạt luật. Train lâu hơn làm loss chọn epoch giảm nhưng AUROC Z24 không tăng (seed 20270905 giảm còn 0,652); whitening lỗi theo kênh giúp HellBridge (+0,012 ở cả 3 seed) nhưng làm Z24 giảm 0,092 vì hiệp phương sai lỗi của setup 5 không đúng cho các setup khác. TimesNet giữ nguyên.

## One healthy-only score head for CLMM-Net on Z24 and HellBridge (q1400 pilot)

- Code: `scripts/run_clmm_two_tail_head.py`, commit `f1e37bb`; protocol `docs/protocol_two_tail_head.md`, written before the run.
- Setup: seed 20270905, batch 60, 50 epochs, patience 10; head S_w = Z_w + w|Z_E|, w in {0, 0.5, 1, 2, 4}, fixed upper-tail directions, w chosen per bridge by healthy-session shift on healthy validation windows only (HellBridge w = 1.0, shift 0.93 against 1.93 at w = 0; Z24 w = 0, shift 57.6 to 58.9 for all w).
- Result: the protocol's pilot rules were applied mechanically and failed on both bridges. HellBridge: AUROC of the selected head 0.872/0.799 at 30/50% loss against 0.838/0.745 for TimesNet and 0.860/0.780 for `clmm_paper`, but recall at FPR <= 5% 0.373/0.284 against 0.512/0.356 for TimesNet (rule 2 fails by more than 0.05) and clean balanced accuracy 0.627 against 0.812. Z24 (fixed upper tail, no label-chosen sign): AUROC 0.304 clean and 0.253/0.207 at 30/50% for `clmm_paper` and the selected head, 0.15-0.20 for the two-sided energy controls (rules 1 and 2 fail). The earlier `clmm_paper` value of 0.696 is exactly 1 - 0.304, so it was the sign-flipped score.
- Reading: no head was accepted and no further selection was made on this seed. On Z24 every energy-based score and the CLMM-Net upper-tail score fall below chance once the label-chosen sign is removed, because the healthy validation and test records lie far above the fit energy distribution (q1410 protocol); the HellBridge AUROC gain comes with a loss of recall at low FPR and of balanced accuracy, so the added energy term is not a free improvement. Rule 3 passed only because the controls themselves are below 0.5.
- Tiếng Việt: lượt thử một seed của đầu chấm điểm q1400 không đạt luật đặt trước ở cả hai cầu, nên không chọn thêm gì trên seed này. HellBridge: AUROC của đầu được chọn cao hơn TimesNet (0,872/0,799 so với 0,838/0,745 ở 30/50% mất kênh) nhưng recall tại FPR ≤ 5% thấp hơn hơn 0,05 (0,373/0,284 so với 0,512/0,356) và balanced accuracy sạch giảm còn 0,627. Z24 với đuôi trên cố định, không dấu chọn theo nhãn: AUROC `clmm_paper` chỉ 0,304 khi đủ kênh (đúng bằng 1 − 0,696, tức giá trị 0,696 cũ là điểm đã đảo dấu), và các điểm năng lượng 0,15-0,20, thấp hơn ngẫu nhiên.
