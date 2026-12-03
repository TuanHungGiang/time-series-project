# Protocol: improving TimesNet on the EADP partition, judged on Z24 (locked before the run)

## Purpose

TimesNet was named the best baseline on the EADP partition (`docs/en/protocol_baselines_eadp.md`, commit 553dec4:
mean AUROC 0.8232; Z24 0.718, HellBridge 0.929). On that partition HellBridge is close to saturated (the spectral
detectors reach AUROC 1.000 because the healthy test windows are the tail of the fit recordings), so at the user's
request the improvement is judged on Z24 and HellBridge only has to not get worse. Partition, preprocessing,
architecture, optimiser, batch size, seeds and metrics are those of the baseline protocol.

## Arms

All arms are TimesNet from the vendored sources at commit 09d81a4, the common preprocessing of the baseline protocol,
early stopping on the mean reconstruction MSE of the checkpoint (`ref`) windows with patience 10 and the best epoch
restored, seeds 20270905, 20270913, 20270929.

| Arm | Training | Window score |
|---|---|---|
| `base` | at most 50 epochs (as the baseline run) | mean squared reconstruction error |
| `long` | at most 200 epochs | mean squared reconstruction error |
| `whiten` | the `base` model (same weights) | Mahalanobis distance of the per-channel log reconstruction MSE |
| `long_whiten` | the `long` model (same weights) | as `whiten` |

Reasons, from training and checkpoint data only: in the baseline run TimesNet's best epoch on Z24 was 47-50 of 50,
so the checkpoint loss was still falling when the budget ended. The mean error over channels lets the channels with
the largest error spread dominate; the earlier whitened residual head gave +0.056 AUROC over a diagonal head on
HellBridge (`NEGATIVE_RESULTS.md`, step 0).

Whitened score: for each window the vector `log(mean_t (x - x_hat)^2 + 1e-12)` over channels (5 on Z24, 75 on
HellBridge). Mean and covariance are estimated on the checkpoint windows (Ledoit-Wolf shrinkage), which the model
did not train on; the score is the squared Mahalanobis distance. Checkpoint windows therefore are in-sample for
this score and are not used for anything else.

`base` is rerun rather than taken from the baseline run so that every arm comes from the same code. If its Z24
seed-mean AUROC differs from 0.718 by more than 0.02, this is reported as run-to-run variation.

## Metrics and threshold

As the baseline protocol: AUROC and pAUC up to FPR 0.05 for damage (states 03-07, 09-17) against healthy test windows
(setups 8-9), recall at FPR 10% and 5%, threshold = 95th percentile (`higher`) of calibration scores (setups 6-7),
damage recall, healthy-test FPR and BA at that threshold, AUROC per damage state, state 08 alarm rate. Per seed and
mean and standard deviation over seeds. The threshold rule is not changed in this step.

## Rule

An arm **improves TimesNet** if all hold:

1. Z24 seed-mean AUROC at least 0.03 above `base`;
2. Z24 AUROC above `base` in each of the three seeds (paired by seed);
3. HellBridge seed-mean AUROC at most 0.01 below `base`;
4. Z24 seed-mean BA at most 0.01 below `base`.

If several arms pass, the improved model is the one with the highest Z24 seed-mean AUROC; arms within 0.005 of it
are ordered `whiten`, `long`, `long_whiten` (fewest changes first). This choice uses test results, so its AUROC is an
optimistic estimate and is stated as such. If no arm passes, TimesNet stays as is and the arms go to
`NEGATIVE_RESULTS.md`.

## Tiếng Việt

**Mục đích:** cải tiến TimesNet (baseline tốt nhất trên cách chia EADP). Theo yêu cầu, chấm chính trên Z24; HellBridge gần bão hòa trên cách chia này nên chỉ
cần không tụt. Cách chia, tiền xử lý, kiến trúc, optimizer, seed, chỉ số giữ như protocol baseline.

**Nhánh:** `base` (tối đa 50 epoch, như lần chạy baseline, chạy lại), `long` (tối đa 200 epoch, cùng dừng sớm patience 10), `whiten` (cùng trọng số `base`,
điểm = khoảng cách Mahalanobis của vector log MSE tái tạo theo từng kênh, trung bình và hiệp phương sai Ledoit-Wolf ước lượng trên cửa sổ chọn epoch),
`long_whiten` (kết hợp). Lý do lấy từ dữ liệu huấn luyện: ở lần chạy baseline TimesNet trên Z24 dừng ở epoch 47-50/50, loss chọn epoch còn giảm; trung bình
lỗi qua kênh để kênh có lỗi dao động lớn lấn át.

**Ngưỡng:** giữ Q95 của cửa sổ calibration (setup 6-7), không đổi ở bước này.

**Luật:** một nhánh cải tiến TimesNet nếu (1) AUROC Z24 trung bình seed cao hơn `base` ít nhất 0,03; (2) cao hơn `base` ở cả 3 seed; (3) AUROC HellBridge không
thấp hơn `base` quá 0,01; (4) BA Z24 không thấp hơn `base` quá 0,01. Nhiều nhánh đạt thì lấy AUROC Z24 cao nhất (chênh dưới 0,005 thì ưu tiên `whiten`, `long`,
`long_whiten`); lựa chọn này dùng kết quả test nên con số là ước lượng lạc quan. Không nhánh nào đạt thì giữ TimesNet và ghi vào `NEGATIVE_RESULTS.md`.
