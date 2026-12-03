# Protocol: clean-input whitening control and scoring-head decomposition for CLMM-Net (locked before the run)

## Purpose

The manuscript (`D:/paper/time_series_shm/main.tex`) reports, at 1,024 points and 50% sensor loss over ten seeds,
ROC-AUC 0.7305 (TimesNet), 0.7309 (adapter only) and 0.7758 (full CLMM-Net) on HellBridge and 0.8183 / 0.8191 /
0.8273 on Z24. Two questions are open:

1. **Is the gain specific to sensor loss?** In the manuscript the whitening head is switched off on complete input,
   so CLMM-Net equals TimesNet there by construction. Step 0a/0c (`step0_sanity.py`, three seeds, HellBridge) already
   gave whitened-head clean AUC 0.861 against 0.809 for native TimesNet (seed 20270905), about the size of the gain
   at 50% loss. This step measures it on both bridges with the manuscript's ten seeds.
2. **Which part of the head carries the gain?** The manuscript's ablation removes the whitened energy `E_m` and the
   error-change term `G_m` together. The error-change term is the difference between the base and the
   adapter-corrected reconstruction, and the adapter-only step changed AUC by less than 0.001.

## Design

Code path, data, partitions, masks (replicates 300-304 at 10%, 30% and 50%), training (backbone 5 epochs, adapter
8 epochs, batch 8, gain weight 0.25, correlation shrinkage 0.5), thresholds and Z24 score direction are those of the
manuscript runner (`whitening_two_bridges_kaggle.py` / `whitening_multiseed_kaggle.py`), with the empty-mask
whitening of `step0_sanity.py`. Seeds: the manuscript's ten (20270905, 20270913, 20270929, 20271011, 20271027,
20271109, 20271123, 20271207, 20271219, 20280103). Only scores are added; nothing is retrained differently.

Scores computed from the same fitted backbone and adapter per seed:

| Name | Reconstruction | Score | Complete input |
|---|---|---|---|
| `timesnet_native` | base | pooled log-MSE | as manuscript |
| `adapter_mse` | adapter | pooled log-MSE | = native |
| `clmm_gain_old` | adapter | log-MSE + 0.25 `G_m` | = native |
| `paper_clmm` | adapter | `E_m` + 0.25 `G_m` (manuscript full model) | = native (head off) |
| `clmm_whitened_residual` | adapter | `E_m` + 0.25 `G_m` | `E` fitted for the empty mask |
| `e_adapter` | adapter | `E_m` only | `E` fitted for the empty mask |
| `e_native` | base | `E_m` only, whitening fitted on base residuals under the same mask | `E` fitted for the empty mask |

`E_m` is the calibrated whitened residual energy of the manuscript (Eq. 2-3, healthy fit windows for the metric,
healthy reference windows for median and scale); `G_m` the bounded error-change term (Eq. 4-5). On complete input
`G_m` = 0 and the adapter is the identity, so `clmm_whitened_residual`, `e_adapter` and `e_native` coincide there.
Z24 keeps the manuscript's score direction: chosen once per seed on labeled clean validation records from
`timesnet_native`, shared by all heads, with `G_m` added as anomaly evidence in either tail. This dependence on
labels is a known limitation and is tested separately.

`paper_clmm`, `adapter_mse` and `timesnet_native` reproduce the manuscript; if their ten-seed means at 50% loss
differ from 0.7758 / 0.7309 / 0.7305 (HellBridge) or 0.8273 / 0.8191 / 0.8183 (Z24) by more than 0.005, this is
reported before any reading.

## Metrics

Per seed, mean over the five masks: ROC-AUC (primary), diagnostic recall (Z24 at FPR 0, HellBridge at FPR 5%),
recall, FPR and BA at the manuscript's mask-matched healthy validation threshold. Contrasts are paired by seed;
95% percentile intervals from 5,000 bootstrap resamples of the ten seed-level differences (seed 20270905). As in
the manuscript, the intervals reflect training seeds on a fixed test split and fixed masks.

## Rules (fixed before the run)

**R1, loss specificity** (per bridge). `gain(c)` = `clmm_whitened_residual` - `timesnet_native` AUC at condition c.
`specific` = gain(50%) - gain(clean).
- *Sensor-loss specific* if mean `specific` >= 0.01 and its interval lies above 0.
- *General scoring gain* if not specific, and the interval of gain(clean) lies above 0.
- *Inconclusive* otherwise.
The manuscript's claim "improves detection under sensor loss" is kept as worded only for a bridge where R1 gives
*sensor-loss specific*; for *general scoring gain* the title, abstract and contributions must say that the head
improves scoring with and without missing sensors.

**R2, components** at 50% loss (also reported at 10% and 30%), AUC contrasts:

| Contrast | Difference |
|---|---|
| whitening, with adapter | `e_adapter` - `adapter_mse` |
| whitening, without adapter | `e_native` - `timesnet_native` |
| error change, with whitening | `clmm_whitened_residual` - `e_adapter` |
| error change, with MSE | `clmm_gain_old` - `adapter_mse` |
| adapter, with whitening | `e_adapter` - `e_native` |
| adapter, with MSE | `adapter_mse` - `timesnet_native` |

A contrast *contributes* if its mean >= 0.01 and its interval lies above 0; *no measurable effect* if the whole
interval lies within (-0.01, 0.01); *harmful* if the interval lies below 0; *inconclusive* otherwise.

No head, weight, shrinkage or mask is changed after the run. Results that contradict the manuscript go to
`NEGATIVE_RESULTS.md`.

## Tiếng Việt

**Mục đích:** trả lời hai câu hỏi của bản thảo CLMM-Net: (1) phần lợi có riêng cho mất sensor không — trong bài, đầu whitening bị tắt khi đủ sensor nên CLMM
bằng TimesNet theo cấu trúc; (2) phần nào của đầu điểm tạo ra phần lợi — ablation trong bài bỏ whitening `E_m` và thành phần thay đổi lỗi `G_m` cùng lúc.

**Thiết kế:** giữ nguyên runner, dữ liệu, mask, huấn luyện, ngưỡng và chiều điểm Z24 của bài, 10 seed như bài. Từ cùng backbone và adapter, tính thêm: whitening
khi đủ sensor, `e_adapter` (chỉ `E_m`), `e_native` (chỉ `E_m` trên phần dư của tái tạo gốc), và `paper_clmm` (tái lập số của bài). Nếu số tái lập lệch quá 0,005 so với
bài thì báo trước khi đọc kết quả.

**Luật R1:** `specific` = (CLMM − TimesNet ở 50%) − (CLMM − TimesNet khi clean). Riêng cho mất sensor nếu trung bình ≥ 0,01 và khoảng tin cậy trên 0; nếu không và phần lợi
khi clean có khoảng trên 0 thì là cải thiện cách chấm điểm nói chung, khi đó tiêu đề, abstract và đóng góp phải đổi.

**Luật R2:** sáu phép so sánh thành phần ở 50% loss (whitening có/không adapter, thay đổi lỗi với whitening/MSE, adapter với whitening/MSE). Đóng góp nếu trung bình ≥ 0,01
và khoảng trên 0; không có tác dụng đo được nếu cả khoảng nằm trong (−0,01; 0,01); có hại nếu khoảng dưới 0; còn lại là chưa kết luận.
