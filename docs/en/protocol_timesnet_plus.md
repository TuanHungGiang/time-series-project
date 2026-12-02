# Protocol: TimesNet with nearest-neighbour scoring and score fusion (locked before the run)

TimesNet is the best of the seven published baselines under protocol v3. Earlier checks on the
same ten HellBridge folds found two ingredients that helped on a new healthy session and one
that did not:

- pooling the healthy recordings of other sessions helped the transmissibility-like spectral
  input (PCA-SPE, damage AUC against the new session 0.559 single, 0.654 multi; CPU run of
  `multi_session.py`) but not TimesNet trained with reconstruction loss (0.567 single, 0.514
  pooled; commit 751853d);
- scoring by cosine distance to the nearest normal embedding is the standard in anomalous sound
  detection under domain shift (DCASE task 2) and has not been tried on TimesNet;
- forcing session invariance (gradient reversal, MixStyle) did not help.

This check applies the first two to TimesNet. The components were chosen after earlier results
on these folds, so a pass here is provisional until it is repeated on a second bridge (Z24,
protocol v3.1).

## Fixed settings

Layout and folds of `multi_session.py` (ten folds, each holding out one healthy recording).
TimesNet: vendored THUML source (commit 09d81a4 of `research/mdr_shm_kaggle`), bandpass_rms,
per-channel z-score fitted on the fit windows, 1,000 updates of 64 windows, fp16 on CUDA with
fp32 fallback, AdamW 1e-3, seed 20270905 (the settings of the session-invariant run after its
amendment 1). Embedding of a window: time mean and standard deviation of the output of the final
TimesNet layer norm, unit length. References for kNN: fit windows of the other healthy recording
of the held-out regime (its sibling), k = 1, score = 1 minus cosine similarity.

## Arms

| Arm | Model | Score |
|---|---|---|
| `single_mse` | TimesNet trained on the sibling recording | reconstruction MSE (rerun of the comparator) |
| `single_knn` | same model | kNN cosine on embeddings |
| `pooled_knn` | TimesNet trained on the nine other healthy recordings | kNN cosine on embeddings, sibling references |
| `trans_pca` | PCA-SPE on the transmissibility-like input (`recording_leakage.repr_transmissibility`), fitted on the fit windows of the nine other healthy recordings | residual energy |
| `fusion` (primary) | `single_mse` and `trans_pca` | mean of the two scores, each standardised by the mean and standard deviation of its scores on the sibling's calibration windows |

Threshold for every arm: 95th percentile of the sibling's calibration-window scores.

## Decision rule

`fusion` counts as an improvement if, in this run,

1. its mean damage AUC against the new session over ten folds is at least 0.03 above the better
   of `single_mse` and `trans_pca`, and
2. its mean over the two P2_NM_Z folds is at least 0.718 (TimesNet single, commit 751853d).

Secondary, reported without changing the verdict: `single_knn` and `pooled_knn` against
`single_mse` (gain of at least 0.03). A failure goes to `NEGATIVE_RESULTS.md`.

## Tiếng Việt

TimesNet là baseline tốt nhất trong bảy baseline theo protocol v3. Trên cùng 10 fold HellBridge, các phép thử trước cho thấy:
gộp recording healthy của nhiều buổi giúp biểu diễn kiểu transmissibility (PCA-SPE, 0,559 → 0,654) nhưng không giúp TimesNet
train bằng loss tái tạo (0,567 → 0,514); chấm điểm bằng khoảng cách cosine tới embedding bình thường gần nhất là chuẩn của DCASE
nhưng chưa thử trên TimesNet; ép bất biến theo buổi đo không giúp. Phép thử này áp dụng hai ý đầu vào TimesNet. Các thành phần được
chọn sau khi đã thấy kết quả trên chính các fold này, nên nếu đạt thì chỉ là tạm thời, cần lặp lại trên Z24 (protocol v3.1).

**Cấu hình:** như lượt session-invariant sau sửa đổi 1 (bandpass_rms, 1.000 bước, batch 64, fp16, seed 20270905). Embedding là trung
bình và độ lệch chuẩn theo thời gian của đầu ra layer norm cuối, chuẩn hóa độ dài. Tham chiếu kNN là cửa sổ fit của recording healthy còn
lại cùng regime, k = 1.

**Nhánh:** `single_mse` (chạy lại comparator), `single_knn`, `pooled_knn` (TimesNet train trên 9 recording, tham chiếu là recording cùng
regime), `trans_pca` (PCA-SPE trên biểu diễn transmissibility, fit trên 9 recording), `fusion` (chính: trung bình điểm của `single_mse` và
`trans_pca`, mỗi điểm chuẩn hóa theo trung bình và độ lệch chuẩn trên cửa sổ calibration). Ngưỡng là phân vị 95 của calibration.

**Luật quyết định:** `fusion` là cải tiến nếu AUC hư hỏng so với buổi mới trung bình 10 fold cao hơn nhánh tốt hơn trong hai thành phần
ít nhất 0,03 **và** trung bình P2_NM_Z ≥ 0,718. `single_knn` và `pooled_knn` so với `single_mse` chỉ là kết quả phụ. Thất bại thì ghi vào
`NEGATIVE_RESULTS.md`.
