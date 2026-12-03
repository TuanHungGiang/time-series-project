# Protocol: spectral-shape scoring head for TimesNet on the EADP partition (locked before the run)

## Purpose

TimesNet scores a window by the MSE between the measured and the reconstructed waveform. MSE grows when the two
waveforms are out of phase even if their energy sits in the same frequency bands. This step replaces only the
score: it measures whether TimesNet reproduces how each channel's energy is distributed over frequency. Hypothesis:
the shape of the spectrum is less sensitive to differences between healthy Z24 setups and still carries damage
that changes that shape. Known risk: normalising each spectrum to unit power removes damage that shows mainly as
a change of energy level.

## Design

One model, two heads. TimesNet is trained exactly as the `base` arm of `docs/en/protocol_timesnet_eadp.md`
(vendored sources 09d81a4, common preprocessing, at most 50 epochs, early stopping on checkpoint MSE with patience
10, best epoch restored), seed 20270905 only, on both bridges. No checkpoint of the earlier runs was saved, so the
model is retrained; the MSE head of this run is the comparison, not the earlier numbers.

| Head | Window score |
|---|---|
| `mse` | mean squared error between preprocessed window and reconstruction (as before) |
| `spectral` | per channel, Welch power spectra of window and reconstruction (`nperseg` 256, `noverlap` 128, Hann, 100 Hz), bins in 0.5-30 Hz kept, each spectrum divided by its sum; squared Hellinger distance `1 - sum_f sqrt(p_f q_f)` between the two; mean over channels |

Both heads use the same threshold rule: 95th percentile (`higher`) of their own calibration scores.

## Metrics

As the baseline protocol, per head: AUROC, pAUC to FPR 0.05, recall at FPR 10% and 5%, recall, FPR and BA at the
threshold, AUROC per damage state, Z24 state 08 alarm rate. Added for Z24: **within-setup AUROC**, healthy test
windows of setup k against damage windows of setup k, for k = 8 and 9 (the only setups with healthy test windows),
and their mean. All window scores of both heads are saved.

## Rule (one seed: decides only whether three seeds are run)

The spectral head goes on to a three-seed run if all hold:

1. Z24 AUROC at least 0.03 above the `mse` head;
2. Z24 recall at FPR 5% and at FPR 10% both above the `mse` head;
3. Z24 within-setup mean AUROC above the `mse` head (the gain is still there with setup held fixed);
4. HellBridge AUROC at most 0.01 below the `mse` head.

Otherwise the head goes to `NEGATIVE_RESULTS.md`. No setting of the head (band, Welch length, distance) is changed
after the run.

## Tiếng Việt

**Mục đích:** thay đầu chấm điểm của TimesNet: thay MSE dạng sóng bằng sai lệch hình dạng phổ (phổ Welch từng kênh của tín hiệu đo và tín hiệu tái tạo, giữ
dải 0,5-30 Hz, chuẩn hóa tổng công suất mỗi kênh bằng 1, khoảng cách Hellinger bình phương, trung bình qua kênh). Giả thuyết: hình dạng phổ ít nhạy với
khác biệt giữa các setup healthy mà vẫn giữ dấu hiệu hư hỏng làm đổi dạng phổ. Rủi ro: chuẩn hóa làm mất hư hỏng thể hiện qua mức năng lượng.

**Thiết kế:** một TimesNet (train như nhánh `base`, 1 seed 20270905, train lại vì không còn checkpoint), hai đầu điểm `mse` và `spectral` trên cùng trọng số,
cùng quy tắc ngưỡng Q95 của calibration. Thêm cho Z24: AUROC trong cùng setup (healthy test setup 8 so với damage setup 8, tương tự setup 9).

**Luật (1 seed, chỉ quyết định có chạy 3 seed hay không):** đầu phổ đi tiếp nếu (1) AUROC Z24 cao hơn `mse` ít nhất 0,03; (2) recall tại FPR 5% và 10% trên
Z24 đều cao hơn; (3) AUROC trong cùng setup trên Z24 cao hơn; (4) AUROC HellBridge không thấp hơn quá 0,01. Không thì ghi vào `NEGATIVE_RESULTS.md`; không
chỉnh dải tần, độ dài Welch hay khoảng cách sau khi chạy.
