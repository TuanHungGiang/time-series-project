# Protocol: band-wise operating deflection shapes next to the relative spectrum (locked before the run)

## Purpose

The retained baseline is `pca_relative`: PCA-SPE on the relative log spectrum, window AUC
0.8161 on Z24 AVT (18 folds) and 0.7351 on HellBridge (10 folds), damage against a held-out
healthy record or session. In the residual band attention run (commit bd3d786) adding complex
coherency of fixed channel pairs to the same PCA gave +0.056 on Z24 AVT (10 pairs from all
five channels) but +0.023 on HellBridge, where the 17 pairs are co-located `y`-`z` pairs of the
AG sensors, and lowered recall at 10% false alarms in all four P1 folds. The attention block
added nothing (identical scores to the PCA on the same features).

Hypothesis, formed after seeing those results: the gain comes from relative phase and sign
between sensors at different positions (the operating deflection shape), which the Z24 pairs
measure and the HellBridge `y`-`z` pairs mostly do not. Pair coherency from 1,024-point
windows (seven Welch segments) is also noisy. This protocol replaces the fixed pairs with the
dominant singular vector of the full cross-spectral matrix in each band (frequency domain
decomposition), which uses all channels, needs no sensor geometry and pools the noise over all
pairs. It is a development experiment on the same two bridges; Z24 is not independent of the
observation that motivated it.

## Fixed input

Folds, windows, channels, fit/ref/cal/same/new/damage groups, threshold and metrics exactly as
in `cross_spectral.py` (commit c652f02): Z24 the five reference channels, pooled fit of the 17
other healthy records of the excitation, 36 folds, Z24 AVT primary; HellBridge the 75 channels
of `axis_compare.py`, fit pool of the nine other healthy recordings, 10 folds. Relative power
block as in `cross_spectral.extract`: 15 bands of 5 log Welch bins (0.5-30 Hz), standardised on
fit windows (`scale_block`).

## Shape block

Per window: Hann segments of 256 points with 128-point overlap (seven segments), no detrend,
FFT bins 0.5-30 Hz (75 bins, the bins of the power block), grouped into the same 15 bands.

1. Band cross-spectral matrix `G_b = sum over segments and the 5 bins of x x^H` (C x C).
2. Dominant eigenvector `u` (unit norm) and its share `s = lambda_1 / trace(G_b)`.
3. Phase: `u <- u * exp(-i * angle(sum_c u_c^2) / 2)`, the rotation that makes `u` as real as
   possible.
4. Sign: per band, `r_b` = leading eigenvector of `sum Re(u) Re(u)^T` over the fold's fit
   windows (sign-free); `u` is negated when `Re(u) . r_b < 0`. Only fit windows are used.
5. Features per band: `Re(u)` (C), `Im(u)` (C), `log(s / (1 - s))` (1). Z24: 11 per band;
   HellBridge: 151 per band.

The shape block is standardised on fit windows and joined to the power block with
`join_blocks` (each block divided by the square root of its dimension).

## Arms

| Arm | Features | Role |
|---|---|---|
| `pca_relative` | power block | baseline, must reproduce 0.8161 / 0.7351 within 0.005 |
| `pca_relative_complex` | power + pair coherency (`cross_spectral`) | control, expected 0.8721 / 0.7582 |
| `pca_relative_shape` | power + shape block | candidate |

All three: PCA keeping 95% of the fit variance, score log1p mean squared residual. No learned
model, no tuning: nothing above is chosen on any score.

## Rule

`pca_relative_shape` is a candidate if, against `pca_relative`, on **both** Z24 AVT (18 folds)
and HellBridge (10 folds): (a) mean window AUC at least 0.03 higher, (b) mean recall at 10%
false alarms not lower, (c) higher in at least 12 of 18 and 6 of 10 folds, (d) mean two-sided
healthy separation at most 0.05 higher. Passing on one bridge only is a signal, not a
candidate. A candidate still needs new data before it is called an improvement.

Reported, not ruled on: the same comparison against `pca_relative_complex`; paired bootstrap
95% intervals (10,000 resamples, seed 20270905); HellBridge recall at 10% false alarms per
regime (P1 against P2); Z24 FVT and all 36 folds; AUC per damage state. If the baseline does not
reproduce, the run is void and nothing is ruled on. Failures go to `NEGATIVE_RESULTS.md`.

## Tiếng Việt

**Mục đích:** baseline giữ nguyên là `pca_relative` (0,8161 Z24 AVT, 0,7351 HellBridge). Ở lần chạy bd3d786, thêm coherency phức của các
cặp kênh cố định vào PCA tăng +0,056 trên Z24 AVT nhưng chỉ +0,023 trên HellBridge (cặp `y`-`z` cùng vị trí), và giảm recall ở cả bốn fold P1;
khối attention không đổi gì. Giả thuyết (đặt ra sau khi xem kết quả đó): phần lợi đến từ pha và dấu tương đối giữa các sensor ở vị trí khác nhau
(dạng dao động vận hành), mà cặp `y`-`z` của HellBridge gần như không đo. Protocol này thay các cặp cố định bằng vector riêng trội của ma trận phổ
chéo đầy đủ trong mỗi dải (FDD): dùng mọi kênh, không cần hình học sensor, gộp nhiễu qua mọi cặp. Đây là thí nghiệm phát triển trên hai cầu cũ.

**Khối dạng dao động:** mỗi cửa sổ, 7 đoạn Hann 256 điểm, 15 dải như khối công suất. `G_b` = tổng `x x^H` trong dải; lấy vector riêng trội `u` và
tỉ lệ `s = lambda_1 / vết`. Xoay pha để `u` thực nhất có thể; dấu cố định theo vector tham chiếu tính chỉ trên cửa sổ fit. Đặc trưng: phần thực, phần
ảo của `u` và `log(s/(1-s))`. Chuẩn hoá trên fit, ghép với khối công suất bằng `join_blocks`.

**Nhánh:** `pca_relative` (phải tái lập trong 0,005), `pca_relative_complex` (đối chứng), `pca_relative_shape` (ứng viên). Đều là PCA 95%, không
có tham số học, không chọn gì theo điểm.

**Luật:** ứng viên nếu so với `pca_relative` trên **cả** Z24 AVT và HellBridge: AUC ≥ +0,03, recall tại FPR 10% không thấp hơn, hơn ở ≥ 12/18 và
≥ 6/10 fold, độ tách healthy hai phía tăng ≤ 0,05. Đạt một cầu chỉ là tín hiệu. Ứng viên vẫn cần dữ liệu mới. Báo cáo thêm (không thuộc luật): so với
`pca_relative_complex`, khoảng bootstrap, recall theo regime P1/P2 trên HellBridge, Z24 FVT và cả 36 fold. Baseline không tái lập thì lần chạy vô hiệu.
