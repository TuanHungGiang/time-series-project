# Protocol: 40 vertical against 75 two-axis channels, TimesNet and PCA (locked before the run)

## Background

All earlier HellBridge checks read only the vertical (`z`) axis of the 40 AL accelerometers
(`data/hellbridge.py`, `read_al40`). The file also holds 18 AG accelerometers with `y` and `z`
axes; 17 `y` axes (all except AG09) and all 18 `z` axes are present in all 50 recordings. A
CPU ablation run outside the repository, before this protocol, kept pooled transmissibility
PCA-SPE fixed and changed only the channels: damage AUC against the new session was 0.654 on
the 40 AL `z` channels and 0.735 on all 75 channels (copied to
`experiments/axis_ablation_precommit/`, a deviation from the rule that protocols are committed
before runs). TimesNet, the best published baseline, has only seen the 40 vertical channels, so
the two are not yet compared on the same input. This check fixes that.

## Threshold correction

Every recording uses 60 windows, so each sibling recording has 10 calibration windows. The
"95th percentile" with `method="higher"` used so far is the largest of those 10 scores; if the
new session were exchangeable with calibration, its expected false-alarm rate would be about
1/11 = 0.09, not 0.05. This check keeps that threshold for continuity (`thr_max`) and adds
recall at a fixed false-alarm rate on the new session (`recall_fpr10`, `recall_fpr05`: the
threshold is set so that 6 or 3 of the 60 new-session windows exceed it). Like AUC these use the
held-out healthy windows as negatives, so they are evaluation metrics, not deployable thresholds.

## Channels

`ch40`: AL01-AL40 `z`. `ch75`: AL01-AL40 `z`, AG01-AG18 `z`, AG01-AG18 `y` except AG09.
Layout and folds of `multi_session.py` (60 windows per recording, ten held-out healthy
recordings, sibling calibration windows).

## Arms

| Arm | Model | Training pool | Channels |
|---|---|---|---|
| `tn_single_40` | TimesNet | sibling recording | 40 |
| `tn_single_75` | TimesNet | sibling recording | 75 |
| `tn_pooled_40` | TimesNet | nine other healthy recordings | 40 |
| `tn_pooled_75` | TimesNet | nine other healthy recordings | 75 |
| `pca_single_40` | transmissibility PCA-SPE | sibling | 40 |
| `pca_single_75` | transmissibility PCA-SPE | sibling | 75 |
| `pca_pooled_40` | transmissibility PCA-SPE | nine others | 40 |
| `pca_pooled_75` | transmissibility PCA-SPE | nine others | 75 |
| `pca_axis_75` | PCA-SPE, level removed within each axis group | nine others | 75 |
| `pca_axis_ratio_75` | as `pca_axis_75` plus the lateral-minus-vertical mean log power per frequency | nine others | 75 |

TimesNet: source commit 09d81a4, bandpass_rms on the arm's channels, fit z-score, 1,000 updates
of 64 windows, fp16 on CUDA with fp32 fallback, AdamW 1e-3, seed 20270905, reconstruction MSE as
score. PCA: log Welch power (256 points, 0.5-30 Hz) of the raw windows minus, at each frequency,
the mean over sensors (over all channels, or within the vertical group of 58 and the lateral
group of 17 for the `axis` arms), standardised on the fit windows, PCA keeping 95% of the
variance, score log1p of the mean squared residual. Every window score is saved.

Expected reproductions: `pca_pooled_40` 0.654 and `pca_pooled_75` 0.735 (deterministic);
`tn_single_40` near 0.57 (0.556-0.570 in earlier runs).

## Questions and rules

1. **Do lateral channels help TimesNet?** Yes if `tn_single_75` is at least 0.03 above
   `tn_single_40` in mean damage AUC against the new session over ten folds (single training
   was TimesNet's better pool in three earlier checks). The pooled pair is reported.
2. **HellBridge reference for model work.** Among `tn_single_75`, `tn_pooled_75`,
   `pca_single_75` and `pca_pooled_75`, the arm with the highest mean AUC becomes the reference
   that later model changes on 75 channels must beat; ties within 0.005 go to the first in the
   order `pca_pooled_75`, `pca_single_75`, `tn_single_75`, `tn_pooled_75`. This is chosen on
   these folds, so it carries no claim; claims need Z24.
3. **Axis-wise level removal (exploratory).** `pca_axis_75` or `pca_axis_ratio_75` is a
   candidate if its mean AUC is at least 0.03 above `pca_pooled_75` and its mean `recall_fpr10`
   is not lower. A candidate is confirmed only on Z24.
4. **Session confound check.** If the drift AUC (new session against sibling calibration) of
   `pca_pooled_75` exceeds that of `pca_pooled_40` by 0.05 or more, the lateral gain is flagged
   as partly session-related. Damage AUC for DS1-DS2 and DS4-DS7 is reported per arm.

Failures go to `NEGATIVE_RESULTS.md`.

## Tiếng Việt

**Bối cảnh:** mọi phép thử HellBridge trước đây chỉ đọc trục `z` của 40 gia tốc kế AL. File còn 18 gia tốc kế AG có trục `y` và `z`; 17 trục `y`
(trừ AG09) và 18 trục `z` có ở cả 50 recording. Một ablation chạy ngoài repo trước protocol này (sai quy trình, ghi lại ở
`experiments/axis_ablation_precommit/`) cho PCA transmissibility gộp 0,654 với 40 kênh và 0,735 với 75 kênh. TimesNet chưa từng được dùng 75 kênh.

**Sửa ngưỡng:** mỗi recording có 60 cửa sổ, nên recording anh em có 10 cửa sổ calibration. "Q95" với `method="higher"` thực chất là giá trị lớn
nhất của 10 điểm; FPR kỳ vọng khoảng 9%, không phải 5%. Giữ ngưỡng này (`thr_max`) để so với trước, thêm recall tại FPR cố định 10% và 5% trên
buổi mới (`recall_fpr10`, `recall_fpr05`), là chỉ số đánh giá chứ không phải ngưỡng triển khai.

**Nhánh:** TimesNet {1 recording, gộp 9} × {40, 75 kênh}; PCA transmissibility {1, 9} × {40, 75}; thêm `pca_axis_75` (trừ mức phổ trong từng nhóm
đứng/ngang) và `pca_axis_ratio_75` (thêm chênh lệch log công suất trung bình ngang − đứng theo tần số). Lưu điểm từng cửa sổ.

**Luật:** (1) kênh ngang giúp TimesNet nếu `tn_single_75` ≥ `tn_single_40` + 0,03. (2) Trong 4 nhánh 75 kênh (TimesNet và PCA, 1 hoặc 9 recording),
nhánh có AUC trung bình cao nhất là mốc HellBridge cho các cải tiến sau; chọn trên chính các fold này nên không phải kết luận. (3) Nhánh chuẩn hóa
theo trục là ứng viên nếu ≥ `pca_pooled_75` + 0,03 và recall tại FPR 10% không thấp hơn; cần Z24 xác nhận. (4) Nếu AUC trôi của `pca_pooled_75` cao
hơn `pca_pooled_40` từ 0,05 trở lên, lợi ích của kênh ngang được đánh dấu là một phần do khác biệt buổi đo.
