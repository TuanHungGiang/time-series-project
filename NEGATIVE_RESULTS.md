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

## Tiếng Việt

Các biến thể không đạt mục tiêu đã nêu. Giữ lại, không xóa.

**Đầu whitening như cách chịu mất sensor** (commit `98e0cb4`, 3 seed, mask 300–304). Trên HellBridge, whitening hơn đầu đường chéo 0,056 AUC khi đủ sensor và 0,050 khi mất 50%. Khoảng cách không tăng khi mất nhiều hơn. Trên Z24 hai đầu chênh nhau tối đa 0,004. Lợi thế trên HellBridge là khác biệt chung về cách chấm điểm, không phải khả năng chịu mất sensor.

**Detector sensor-set dự đoán chéo (v1)** (commit `087450c`, seed 20270905, mask 300–304). AUC 0,459 khi đủ sensor và 0,458 khi mất 50%, trong khi TimesNet cùng seed đạt 0,809. Detector không phân biệt được damage và healthy, nên AUC phẳng không chứng minh được độ bền. Nguyên nhân có thể là dự đoán chéo chỉ phản ứng khi quan hệ giữa các sensor thay đổi. Không chỉnh tham số nào theo cửa sổ test sau đó.

**Biểu diễn phổ và transmissibility để phát hiện trên buổi đo mới** (5 regime HellBridge, mỗi regime 2 fold). Gộp 10 fold, AUC damage so với buổi healthy mới chỉ 0,49–0,56 với mọi biểu diễn. Biểu diễn tương đối giữa các sensor đạt 0,73 khi so với healthy cùng buổi nhưng 0,56 với buổi mới, vẫn tách hai buổi healthy với AUC 0,70 và báo nhầm 43% cửa sổ buổi mới. Độ lệch năng lượng theo sensor đạt 0,727 ở P2_NM_Z nhưng chỉ 0,46–0,51 ở bốn regime còn lại. Triệt tiêu phổ kích thích chung không làm các buổi healthy giống nhau hơn.

**Huấn luyện nhiều điều kiện trên Z24** (lặp lại kết quả HellBridge, commit `46d3a18`, 36 fold). Record healthy giữ lại vẫn gần như tách được hoàn toàn khỏi record huấn luyện (AUC 0,96–1,00) với mọi biểu diễn phổ và mọi cách gộp, FPR trên record mới 0,78–1,00. AUC damage so với record mới: transmissibility PCA 0,64/0,67/0,65, MSD dải tần 0,47/0,53/0,51 (single/multi/cross_only). PCA miền thời gian và năng lượng xuống 0,31–0,40, dưới mức ngẫu nhiên. Theo luật đặt trước, transmissibility không lặp lại, MSD dải tần lặp lại nhưng vẫn gần ngẫu nhiên với FPR 0,78. Trên Z24, khác biệt giữa các ngày đo lớn hơn tác động của hư hỏng lên đặc trưng.

**Biến thể đầu vào A, B, C cho TimesNet theo protocol v3** (commit `9c56c39`, bandpass_rms, 1 seed). HellBridge base/A/B/C/ABC: AUC 0,789/0,750/0,809/0,769/0,780; AUC trôi healthy test so với calibration 0,835/0,845/0,829/0,748/0,736; loss healthy giữ lại 0,009/0,045/0,009/0,016/0,009. Z24 base/B/C/BC: AUC 0,632/0,724/0,538/0,536, recall tối đa 0,26. Cùng cấu hình base, lần chạy trước cho 0,796 (HellBridge) và 0,690 (Z24), nên chênh lệch khoảng 0,02 trên HellBridge và 0,06 trên Z24 nằm trong dao động giữa các lần chạy. Cửa sổ chồng nhau (A) làm AUC giảm và loss healthy giữ lại tăng. Lấy mẫu lại (C) giảm trôi trên HellBridge nhưng giảm AUC và về mức ngẫu nhiên trên Z24. Tăng cường (B) cao hơn base trên cả hai cầu nhưng các tiêu chí chỉ dùng healthy không đổi, nên chưa được chọn từ kết quả này. DS5 vẫn ở mức ngẫu nhiên với mọi biến thể.

**Huấn luyện TimesNet bất biến theo buổi đo trên HellBridge** (commit `751853d`, sửa đổi 1: batch 64, fp16; 10 fold, 1 seed). Trung bình 10 fold single/pooled/invariant: AUC hư hỏng so với buổi mới 0,567/0,514/0,529; AUC trôi 0,498/0,576/0,555; FPR buổi mới 0,065/0,043/0,032. Độ chính xác bộ phân loại buổi đo 0,125 so với mức đoán bừa 0,111, tức encoder đã bỏ được thông tin buổi đo. Luật quyết định: chính và phụ đều không đạt, kết luận không cải tiến. Phân tích sau (chỉ P2_NM_Z): AUC hư hỏng 0,718/0,462/0,517, AUC trôi 0,802/0,717/0,608; bốn regime SM gần mức ngẫu nhiên với mọi nhánh. Gộp 9 buổi làm AUC của P2_NM_Z giảm từ 0,72 xuống 0,46, và bỏ thông tin buổi đo không khôi phục được. Trên HellBridge mỗi trạng thái hư hỏng cũng là một recording riêng, nên model học cách bỏ qua khác biệt giữa các buổi cũng bỏ qua phần lớn hư hỏng.

**Đặc trưng dao động riêng với phân tích ngoại lai trên HellBridge** (commit `528d339`, kết quả xác định, 10 fold). AUC hư hỏng so với buổi mới, trung bình 10 fold: 0,504 (single_maha), 0,505 (chỉ tần số), 0,505 (chỉ dạng dao động), 0,539 (pooled), 0,542 (pooled bỏ thành phần chính); AUC trôi 0,683. Trên P2_NM_Z: 0,679 so với buổi mới nhưng 0,892 so với healthy cùng buổi, trôi 0,852. Luật quyết định không đạt (0,504 < 0,617; 0,679 < 0,718). Đỉnh tham chiếu khác nhau giữa hai fold của cùng regime, và ở 4/5 regime fold train trên UDS 02, test trên UDS 01 cho AUC thấp hơn (nhiều fold dưới 0,5). Khác biệt giữa hai recording healthy lớn hơn tác động của hư hỏng ngay cả với tần số và dạng dao động, nên không chỉ do mức kích thích. Có thể dạng dao động cưỡng bức phụ thuộc kích thích, hoặc các recording hư hỏng gần về thời gian hay cách lắp đặt với một recording healthy hơn; cần metadata để kiểm tra.
