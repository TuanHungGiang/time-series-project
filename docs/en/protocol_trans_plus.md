# Protocol: improving the pooled transmissibility detector (locked before the run)

The strongest detector on a new healthy HellBridge session so far is not a neural network:
PCA-SPE on the transmissibility-like input (log Welch power minus, at each frequency, its mean
over the 40 sensors), fitted on the fit windows of the nine other healthy recordings. It gave a
damage AUC against the new session of 0.654 over ten folds (commit 96a9cab, deterministic),
against 0.556 for TimesNet, but stayed near chance for DS4-DS7. That detector was found by
looking at results on these folds, so this check is split in two stages.

## Stage 1: exploration on HellBridge (this run, no verdict)

Same folds, groups and threshold as `timesnet_plus.py` (sibling calibration windows, 95th
percentile). Features standardised with the mean and deviation of the pooled fit windows.

| Arm | Change from `trans_pca` | Source of the idea |
|---|---|---|
| `trans_pca` | none (reference, Welch 256 points, 0.39 Hz bins) | earlier runs |
| `trans_msd` | Mahalanobis distance with Ledoit-Wolf shrinkage instead of PCA residual | Worden et al. 2000 |
| `trans_knn` | Euclidean distance to the nearest pooled fit window | DCASE task 2 kNN scoring |
| `trans_ae` | MLP autoencoder (D-256-32-256-D, ReLU, AdamW 1e-3, weight decay 1e-4, 500 full-batch epochs, seed 20270905), reconstruction MSE | learned version of PCA-SPE |
| `trans_pca_fine` | Welch 512 points (0.20 Hz bins), PCA-SPE | small frequency shifts of DS4-DS7 fall inside one 0.39 Hz bin |

The arm with the highest mean damage AUC against the new session over the ten folds is carried
to stage 2. Ties within 0.005 go to the simpler arm in the order pca, pca_fine, msd, knn, ae.
Stage 1 changes no conclusion by itself and every arm's result is reported.

## Stage 2: confirmation on Z24 (rule fixed now, run later)

Under protocol v3.1 (to be locked before it runs: five reference channels, all windows, all
healthy training records pooled per excitation), the stage-1 arm counts as an improvement if
its record-level damage AUC against held-out healthy records is at least 0.03 above TimesNet
trained under the same v3.1 split. Nothing in stage 2 may be chosen after looking at Z24 test
results.

## Tiếng Việt

Detector mạnh nhất trên buổi healthy mới của HellBridge hiện là PCA-SPE trên biểu diễn kiểu transmissibility, fit trên 9 recording healthy
(0,654 so với 0,556 của TimesNet), nhưng DS4–DS7 vẫn gần ngẫu nhiên. Vì detector này được tìm ra sau khi xem kết quả trên chính các fold
này, phép thử chia làm hai giai đoạn.

**Giai đoạn 1, khám phá trên HellBridge (lượt này, không có kết luận):** cùng fold, nhóm test và ngưỡng như `timesnet_plus.py`. Năm nhánh:
`trans_pca` (tham chiếu), `trans_msd` (Mahalanobis Ledoit-Wolf), `trans_knn` (khoảng cách tới cửa sổ fit gần nhất), `trans_ae` (autoencoder MLP),
`trans_pca_fine` (Welch 512 điểm, bin 0,20 Hz, vì dịch tần số nhỏ của DS4–DS7 nằm gọn trong một bin 0,39 Hz). Nhánh có AUC trung bình cao nhất
được mang sang giai đoạn 2; chênh dưới 0,005 thì chọn nhánh đơn giản hơn.

**Giai đoạn 2, xác nhận trên Z24 (luật khóa ngay bây giờ, chạy sau):** theo protocol v3.1 (5 kênh tham chiếu, mọi cửa sổ, gộp mọi record
healthy theo kiểu kích thích; sẽ khóa trước khi chạy), nhánh được chọn là cải tiến nếu AUC hư hỏng mức record so với record healthy giữ lại cao
hơn TimesNet cùng split ít nhất 0,03. Không chọn gì ở giai đoạn 2 sau khi xem kết quả test Z24.
