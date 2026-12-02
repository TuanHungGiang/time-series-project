# Protocol v3.1: Z24 on the five reference channels, held-out healthy records (locked before the run)

## Purpose

On HellBridge (75 channels, ten held-out healthy recordings), PCA-SPE on the relative log
spectrum gave damage AUC 0.735 against the new session, a cross-sensor ridge 0.761 (not a
candidate by its rule; it separated the two healthy recordings of a regime more than PCA did,
two-sided separation 0.846 against 0.683, computed after seeing the results), and TimesNet at
most 0.57. This protocol asks the same questions on Z24, where the ridge has never run.

Independence: the relative-spectrum PCA input was already run on Z24 (`z24_multi_condition.py`,
damage AUC 0.64-0.67 against a new record, on per-setup vertical channels), so for `pca` this
is a repetition on a new channel set and split, not an independent confirmation. `ridge_xs` and
`ridge_stab` have never been run on Z24.

## Data and split

- Records: the 36 healthy records (states 01 and 08, nine setups, AVT and FVT) and the 252
  damaged records (states 03-07 and 09-17) of the manifest; state 02 stays excluded. The locked
  train/val/test record split is not used; damage labels only enter the metrics.
- Channels: the five reference responses R1V, R2V, R2L, R2T, R3V (three positions; R2 in three
  directions). They are present in all 288 records (checked before this protocol), so one model
  per excitation can pool all setups.
- Windows: the first 60 consecutive 1,024-point windows of each record (100 Hz), linear
  detrend. Healthy records use the twelve-window time blocks of `multi_session.py`: 5 fit,
  1 reference, 2 calibration, 4 same-session.
- Folds: per excitation, each of the 18 healthy records is held out once (36 folds). Pools:
  `pooled` = the other 17 healthy records of that excitation; `single` = the other healthy
  record of the same setup and excitation (the other healthy state).
- Groups per fold: `new` = all 60 windows of the held-out record; `cal` and `same` = the
  calibration and same-session windows of the pool; `damage` = all windows of the 126 damaged
  records of that excitation.
- Threshold: the 95th percentile (`method="higher"`) of the pool's calibration windows (170
  windows for `pooled`, 10 for `single`, where it is their maximum).

## Arms

Spectral input as in `spectral_ladder.py`: log Welch power (256 points, half overlap,
0.5-30 Hz, 75 bins) per channel and window, `L[c, f]`.

| Arm | Pool | Detector |
|---|---|---|
| `pca` | pooled | relative spectrum `L - mean_c L`, standardised on fit windows, PCA 95% of variance, log1p mean squared residual |
| `ridge_xs` | pooled | as in `spectral_ladder.py`: one ridge per (target channel, bin) from the other four channels at that bin, reference = mean of the other four (no leakage), penalty chosen from {0.1, 1, 10, 100, 1000} on the pool's reference windows, score log1p mean of squared standardised errors |
| `ridge_stab` | pooled | `ridge_xs` with stability weights (exploratory, below) |
| `tn_single` | single | TimesNet (source commit 09d81a4), bandpass_rms, fit z-score, 1,000 updates of 64 windows, fp16 on CUDA with fp32 fallback, AdamW 1e-3, seed 20270905, reconstruction MSE |
| `tn_pooled` | pooled | the same TimesNet on the pooled fit windows |

**Stability weights (`ridge_stab`).** On the pool's fit windows, for each (channel c, bin f),
the standardised ridge errors are split into the variance of the per-record means (between
records, B) and the mean within-record variance (W). Weight w = W / (W + B). Score: log1p of
the w-weighted mean of the squared standardised errors over (c, f). Relations that differ
between healthy records count less.

**HellBridge companion run.** `ridge_stab` is also run on HellBridge with the inputs, folds and
pool of `spectral_ladder.py` (75 channels), next to `pca` and `ridge_xs` recomputed as
references (expected 0.735 and 0.761). It is exploratory there and does not enter a rule.

## Metrics

Per fold: window AUC of damage against the new record, against same-session windows, drift
AUC (new against calibration) and two-sided separation max(drift, 1 - drift), recall at 10%
and 5% false alarms on the new record, recall and new-record false-alarm rate at the
threshold. Record level: for each fold, the median window score of the held-out record and of
each damaged record; the leave-one-record-out record AUC is the share of damaged records whose
median exceeds the held-out record's median, averaged over folds. Every window score is saved.

## Rules

Means are over the 36 folds; paired bootstrap 95% intervals over folds (10,000 resamples, seed
20270905) are reported and are not part of the rules.

1. **Primary: does cross-sensor prediction add to the same representation?** `ridge_xs` is
   better than `pca` if (a) its mean window AUC is at least 0.03 higher, (b) its mean recall at
   10% false alarms is not lower, (c) it is higher in at least 22 of 36 folds, and (d) its mean
   two-sided separation is at most 0.05 above that of `pca`.
2. **Exploratory: stability weighting.** `ridge_stab` is evaluated against `pca` with the same
   four conditions and compared with `ridge_xs`. A pass is a candidate for a band-wise
   predictor with stability weighting, to be confirmed on new data, not a conclusion.
3. **Representation against TimesNet (repetition, not independent).** `pca` repeats the
   HellBridge ordering if its mean window AUC is at least 0.03 above the better of
   `tn_single` and `tn_pooled`.

If rule 1 fails, the conclusion is limited to this ridge on these five channels; failures go to
`NEGATIVE_RESULTS.md`. Results by excitation and damage state are reported, not ruled on.

## Tiếng Việt

**Mục đích:** lặp lại trên Z24 các câu hỏi đã hỏi trên HellBridge, nơi PCA phổ tương đối đạt 0,735, ridge dự đoán chéo 0,761 (không đạt luật, và
tách hai buổi healthy mạnh hơn PCA: 0,846 so với 0,683, tính sau khi xem kết quả), TimesNet tối đa 0,57. PCA phổ tương đối đã chạy trên Z24 trước đây,
nên với `pca` đây là lặp lại; `ridge_xs` và `ridge_stab` chưa từng chạy trên Z24.

**Dữ liệu và split:** 36 record healthy (trạng thái 01 và 08, 9 setup, AVT và FVT) và 252 record hư hỏng; bỏ split khóa cũ, nhãn chỉ dùng tính chỉ số.
Năm kênh tham chiếu R1V, R2V, R2L, R2T, R3V (3 vị trí, R2 đủ ba hướng) có ở cả 288 record. 60 cửa sổ 1.024 điểm mỗi record, khối thời gian như
HellBridge. Mỗi kiểu kích thích, lần lượt giữ lại 1 trong 18 record healthy (36 fold). `pooled` = 17 record healthy còn lại cùng kích thích;
`single` = record healthy còn lại cùng setup, cùng kích thích. Hư hỏng = cả 126 record cùng kích thích. Ngưỡng: Q95 của cửa sổ calibration trong pool.

**Nhánh:** `pca`, `ridge_xs` (giữ nguyên cấu hình HellBridge), `ridge_stab` (khám phá: trọng số w = W/(W+B) theo phương sai sai số trong và giữa các
record healthy), `tn_single`, `tn_pooled`. Chạy kèm `ridge_stab` trên HellBridge (không thuộc luật).

**Luật:** (1, chính) `ridge_xs` hơn `pca` nếu AUC ≥ `pca` + 0,03, recall tại FPR 10% không thấp hơn, hơn ở ≥ 22/36 fold, và độ tách healthy hai phía
không cao hơn `pca` quá 0,05. (2, khám phá) `ridge_stab` xét cùng bốn điều kiện. (3, lặp lại) `pca` ≥ TimesNet tốt hơn + 0,03. Không đạt luật 1 thì kết
luận chỉ giới hạn ở ridge này trên 5 kênh, ghi vào `NEGATIVE_RESULTS.md`.
