# Protocol: detectors on the 75-channel relative spectrum (locked before the run)

## Purpose

On HellBridge, pooled transmissibility PCA-SPE on 75 channels gave damage AUC 0.735 against the
new session (`axis_compare.py`, commit 3414c7f), against at most 0.57 for TimesNet on the same
channels. Before building a deep model on this representation, this check asks, on the same
input, fit pool and folds: (A) do simple nonlinear detectors beat PCA, (B) does predicting each
sensor from the others (a learned transmissibility) beat PCA, (C) does ignoring weakly excited
frequency bins help across sessions. A deep attention model is considered only if (A) or (B)
shows a gain.

## Fixed input

Layout and folds of `multi_session.py` (60 windows per recording, ten held-out healthy
recordings). Channels: the 75 of `axis_compare.py` (AL01-AL40 `z`, AG01-AG18 `z`, AG `y` except
AG09). Per window and channel, log Welch power of the raw window (256 points, half overlap,
0.5-30 Hz, 75 bins): `L[c, f]`. Fit pool: fit windows of the nine other healthy recordings;
`ref` windows of the same nine recordings are a healthy validation set used only where stated.
Groups and metrics as in `axis_compare.py`: sibling calibration windows (threshold = their
maximum), AUC against the new session and same-session healthy windows, drift AUC, recall at a
false-alarm rate of 10% and 5% on the new session. Every window score is saved.

## Arms

All arms standardise their features with the mean and deviation of the fit pool.

| Arm | Score | Question |
|---|---|---|
| `pca` | relative spectrum `R = L - mean_c L` (75 x 75 features), PCA keeping 95% of variance, log1p mean squared residual. Reproduces `pca_pooled_75` (0.735). | reference |
| `msd` | Mahalanobis distance on `R`, Ledoit-Wolf shrinkage | A |
| `knn` | Euclidean distance on `R` to the nearest fit window, divided by sqrt(dimension) | A |
| `mlp_ae` | MLP autoencoder on `R` (D-256-32-256-D, ReLU, AdamW 1e-3, weight decay 1e-4, 500 full-batch epochs, seed 20270905), mean squared reconstruction error | A |
| `ridge_xs` | cross-sensor ridge prediction, below | B |
| `pca_excite` | `pca` scored only on excited bins, response-based mask, below | C |
| `pca_excite_as` | same, mask from the shaker accelerometer `AS` (oracle, HellBridge only) | C |

**`ridge_xs`, masked before referencing (no leakage).** For each target sensor c (all 75 in
turn) the reference is the mean of the other 74 sensors only, `m_c[f] = mean_{j != c} L[j, f]`.
Inputs are `L[j, f] - m_c[f]` for the 74 others at the same bin f, the target is
`L[c, f] - m_c[f]`. Computing the reference over all 75 sensors would make the target equal to
minus the sum of the other inputs, which a linear model learns exactly; the masked reference
removes that identity. One ridge model per (c, f) on standardised inputs and target, closed
form. The penalty is chosen per fold from {0.1, 1, 10, 100, 1000} by the mean squared error on
the pooled `ref` windows, one value for all (c, f). Score: log1p of the mean over (c, f) of the
squared prediction error divided by the error variance on the fit windows. Test-time masking is
fixed to leaving out each single sensor in turn.

**Excitation mask.** For a window, the common spectrum `M[f] = mean_c L[c, f]` (response-based)
or the log Welch power of `AS` (oracle). Bins with `M[f] >= max_f M[f] - 3.0` are kept (within a
factor of about 20 in power of the strongest bin), at least the 5 strongest bins. The PCA of
`pca` is reused; the window's standardised features on the kept bins (all 75 sensors) are
projected on the principal axes restricted to those dimensions (least squares, ridge 1e-6), and
the score is log1p of the mean squared residual over the kept dimensions. With all bins kept
this equals `pca`. `AS` is recorded on `y` in 20 recordings and `z` in 30; the recorded axis is
used.

TimesNet is not rerun. Linear algebra of `ridge_xs` and `mlp_ae` runs on CUDA when available,
the rest on CPU.

## Amendment 1 (after the first fold, before any ridge result)

On Kaggle the batched CUDA solve of `ridge_xs` stopped with an illegal memory access in MAGMA
(`sgetrf_batched`) after the first fold's `pca`, `msd`, `knn` and `mlp_ae`. `ridge_xs` now runs
on CPU; nothing else changes and finished arms are kept. Tiếng Việt: `ridge_xs` chuyển sang CPU vì
lỗi bộ nhớ CUDA trong MAGMA; các nhánh khác giữ nguyên.

## Rule

An arm is a **candidate** if, over the ten folds, (1) its mean damage AUC against the new
session is at least 0.03 above `pca`, (2) its mean recall at 10% false alarms is not lower than
that of `pca`, and (3) it is above `pca` in at least 6 of 10 folds. A paired bootstrap 95%
interval of the mean AUC difference over folds (10,000 resamples, seed 20270905) is reported
but is not part of the rule. Candidates are not conclusions: they go to Z24 under protocol v3.1.
`pca_excite_as` uses a channel that Z24 does not have and can only inform the gap between the
response-based and the oracle mask. If no arm is a candidate, the evidence for a deep model
on this representation is weak, and the result goes to `NEGATIVE_RESULTS.md`. Results for
P2_SM_Y and P2_SM_Z are reported separately but do not enter the rule.

## Tiếng Việt

**Mục đích:** trên cùng đầu vào (phổ log tương đối của 75 kênh), cùng tập fit (9 recording healthy) và cùng fold, kiểm tra (A) detector phi tuyến
đơn giản có hơn PCA không, (B) dự đoán từng sensor từ các sensor còn lại (transmissibility học được) có hơn PCA không, (C) bỏ các bin tần số
kích thích yếu có giúp khi đổi buổi đo không. Chỉ làm model attention kiểu CATCH nếu (A) hoặc (B) có lợi.

**Nhánh:** `pca` (tham chiếu, phải ra 0,735), `msd` (Mahalanobis Ledoit-Wolf), `knn`, `mlp_ae` (A); `ridge_xs` (B); `pca_excite` (mặt nạ kích thích
từ phổ chung của đáp ứng) và `pca_excite_as` (mặt nạ từ gia tốc shaker `AS`, chỉ để tham khảo vì Z24 không có) (C).

**Chống rò rỉ ở `ridge_xs`:** che trước, tính tham chiếu sau. Với sensor đích c, tham chiếu chỉ là trung bình của 74 sensor còn lại; nếu lấy trung
bình cả 75 kênh thì đích đúng bằng âm tổng các đầu vào. Một ridge cho mỗi (sensor, tần số), hệ số phạt chọn trên cửa sổ `ref` healthy theo lưới cố
định. Mặt nạ lúc test cố định: lần lượt che từng sensor.

**Mặt nạ kích thích:** giữ các bin có phổ chung ≥ cực đại − 3,0 (log tự nhiên, khoảng 20 lần công suất), tối thiểu 5 bin; chấm phần dư PCA chỉ trên
các chiều được giữ bằng phép chiếu trên phần quan sát được.

**Luật:** một nhánh là ứng viên nếu AUC trung bình ≥ `pca` + 0,03, recall tại FPR 10% không thấp hơn `pca`, và cao hơn `pca` ở ít nhất 6/10 fold.
Báo cáo thêm khoảng tin cậy bootstrap 95% theo cặp fold (không thuộc luật). Ứng viên phải xác nhận trên Z24. Không nhánh nào đạt thì ghi vào
`NEGATIVE_RESULTS.md`. P2_SM_Y và P2_SM_Z báo cáo riêng, không thuộc luật.
