# Protocol: negative controls for residual whitening, per-state and threshold-normalised outputs (locked before the run)

## Purpose

The interim head split (`protocol_clmm_head_split.md`, 3 HellBridge / 2 Z24 seeds) attributes the CLMM-Net gain to
the whitened residual energy `E`, with similar size on complete input and at 50% loss. `E` differs from pooled MSE in
two ways at once: (a) each sensor's residual is standardised by its healthy deviation, and (b) the standardised
residuals are decorrelated with the healthy cross-sensor correlation (Cholesky factor, shrinkage 0.5). This step
asks which of the two carries the gain, and whether the *correct* healthy correlation is needed or any correlation
of the same spectrum would do. It also produces the per-window outputs needed for the manuscript figures
(threshold-normalised score timelines, recall per damage state, exceedance curves) and two robustness readings
(Z24 AUC without the label-chosen score direction, window-level bootstrap).

The head-split run itself is replaced by this run: the code path is `clmm_head_split.py` unchanged, all its heads
are kept, and its rules R1 and R2 are applied to this run's output as written in that protocol.

## Design

Data, partitions, masks (replicates 300-304 at 10%, 30%, 50%), training (backbone 5 epochs, adapter 8 epochs,
batch 8, gain weight 0.25, shrinkage 0.5), thresholds (mask-matched healthy validation q90) and Z24 score direction
are those of `clmm_head_split.py`. Seeds: the manuscript's ten. Only two scores are added, both on the base TimesNet
reconstruction and computed per availability mask exactly as `e_native` (healthy fit windows for the metric, healthy
reference windows for median and scale):

| Name | Per-sensor standardisation | Cross-sensor metric |
|---|---|---|
| `e_native` (existing) | healthy deviation | healthy correlation, shrinkage 0.5 |
| `e_diag` | healthy deviation | identity (no decorrelation) |
| `e_perm` | healthy deviation | the same shrunk correlation with sensor order permuted |

The permutation for `e_perm` is a derangement of the retained sensors, drawn once per mask from a generator seeded
with 20271201 and the retained sensor indices, so it is identical across seeds and bridges for the same mask. The
permuted matrix has the same eigenvalues as the healthy one but assigns correlations to the wrong sensor pairs.

## Rules (fixed before the run)

**R3, whitening controls**, AUC contrasts at each condition (clean, 10%, 30%, 50%); primary readings are clean and
50%:

| Contrast | Difference | Question |
|---|---|---|
| R3a correlation | `e_native` - `e_diag` | does decorrelation add beyond per-sensor scaling? |
| R3b correct structure | `e_native` - `e_perm` | is the healthy correlation needed, or any of its spectrum? |
| R3c scaling | `e_diag` - `timesnet_native` | does per-sensor scaling alone improve on pooled MSE? |

Paired by seed (mean over the five masks), 95% percentile intervals from 5,000 bootstrap resamples of the seed
differences. Classes as in R2: *contributes* (mean >= 0.01, interval above 0), *no measurable effect* (interval
inside (-0.01, 0.01)), *harmful* (interval below 0), *inconclusive* otherwise.

Reading, per bridge: the manuscript may attribute the gain to healthy cross-sensor correlation only if R3a and R3b
both *contribute* at 50% loss. If R3c contributes and R3a does not, the text must say that per-sensor standardisation
of residuals carries the gain. Any other pattern is reported as found.

## Additional outputs (descriptive, no decision attached)

1. **Z24 fixed direction.** AUC of the non-gain heads with the upper tail as anomaly for every seed, i.e. without the
   label-chosen direction (`timesnet_native`, `adapter_mse`, `e_adapter`, `e_native`, `e_diag`, `e_perm`).
2. **Window-level bootstrap.** For `e_native` - `timesnet_native` and `paper_clmm` - `timesnet_native` at clean and
   50%: 5,000 stratified resamples of test windows (healthy and damaged separately, the same resample for all seeds
   and masks), AUC averaged over seeds and masks. On HellBridge all healthy test windows come from the two
   development recordings, so this interval does not cover recording-to-recording variation.
3. **Recall per damage state** at the mask-matched validation threshold, per head, clean and 50%.
4. **Threshold-normalised scores** `z = (s - tau) / d` per test window, where `tau` is the mask-matched validation
   threshold and `d` the robust scale of the healthy validation scores under the same mask (1.4826 MAD, at least a
   quarter of their standard deviation); an alarm is `z >= 0`. (Amended before the run: the whitened scores are
   centred log energies that can be negative, so the ratio `s / tau` is not defined for them.) Median and
   interquartile range over seeds and masks per test window, and **exceedance curves** (share of damaged windows
   with `z >= x`), for `timesnet_native`, `e_native` and `paper_clmm`, clean and 50%.

No head, weight, shrinkage, permutation or mask is changed after the run. Results that contradict the manuscript go
to `NEGATIVE_RESULTS.md`.

## Tiếng Việt

**Mục đích:** `E` khác MSE gộp ở hai điểm: (a) chuẩn hoá residual từng sensor theo độ lệch healthy, (b) khử tương quan chéo sensor bằng tương quan healthy. Lượt
này tách hai phần đó và kiểm tra xem có cần đúng tương quan healthy không. Lượt chạy thay cho lượt head-split (giữ nguyên code và luật R1, R2), đồng thời lưu điểm
từng cửa sổ để vẽ hình.

**Đầu điểm thêm:** `e_diag` (chỉ chuẩn hoá từng sensor, ma trận đơn vị) và `e_perm` (cùng ma trận tương quan nhưng hoán vị thứ tự sensor, cố định theo mask).

**Luật R3:** R3a `e_native − e_diag` (tương quan có thêm gì không), R3b `e_native − e_perm` (có cần đúng cấu trúc không), R3c `e_diag − timesnet_native` (chỉ chuẩn
hoá đã đủ chưa). Phân loại như R2. Chỉ được viết "lợi ích đến từ tương quan chéo cảm biến healthy" khi R3a và R3b đều *contributes* ở 50% loss; nếu R3c đóng góp mà
R3a không, phải viết là lợi ích đến từ chuẩn hoá residual từng sensor.

**Đầu ra mô tả:** AUC Z24 không dùng chiều chọn bằng nhãn; bootstrap theo cửa sổ test; recall theo từng trạng thái hư hỏng; điểm chuẩn hoá theo ngưỡng `z = (s − τ)/d` (không dùng `s/τ` vì điểm whitening có thể âm) và
đường vượt ngưỡng.
