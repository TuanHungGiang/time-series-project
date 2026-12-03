# Protocol: seven baselines with one common preprocessing on the EADP partition (locked before the run)

## Purpose

Train the published baselines PCA-SPE, LSTM-AE, TranAD, TimesNet, ModernTCN, ScatterAD and the 1D CNN
autoencoder on both bridges with the same input pipeline, the same partition and the same training budget,
three seeds each, to name the best baseline before any model change. Partition: `docs/en/protocol_eadp_split.md`
(Z24 AVT state 01 setups 1-4 fit / 5 checkpoint / 6-7 calibration / 8-9 healthy test, damage states 03-07 and
09-17, state 08 reported apart; HellBridge P2_NM_Z active windows, each UDS recording split 70/10/10/10 in time,
damage DS1-DS8). Z24 uses the five reference channels, HellBridge the 75 channels of `axis_compare.py`.

## Common preprocessing (identical for every model and both bridges)

Applied to every window, statistics from fit windows only:

1. 1,024-point non-overlapping windows at 100 Hz, linear detrend per channel (loaders of `eadp_split.py`).
2. Zero-phase 4th-order Butterworth band-pass 0.5-30 Hz (`sosfiltfilt`, per window). Both bridges' modes of
   interest lie in this band and it removes drift and high-frequency noise the models would otherwise spend
   capacity on.
3. Window RMS normalisation: the window is divided by its RMS over all channels and time. This removes the
   excitation level (traffic and wind on Z24, shaker gain on HellBridge), which changes between acquisitions,
   and keeps the energy ratios between sensors, which carry the damage information in the spectral
   experiments.
4. Per-channel z-score with the mean and standard deviation of the fit windows.

Model-specific input transforms of the original code are kept (TranAD's min-max scaling fitted on fit windows).
This pipeline equals `bandpass_rms` of `benchmark_v2.py`, which gave the best TimesNet results on both bridges
in the earlier development runs; that choice was made after seeing those runs and is stated here.

## Models and training

Model code: the vendored sources `research/mdr_shm_kaggle` at commit 79ae19086f2e037e84a686ec2b646d8fb44a909d
(LSTM-AE, TranAD, TimesNet, ModernTCN, ScatterAD) and `models/cnn_ae_1d.py`; architectures and optimisers as
there (AdamW 1e-3 for the reconstructors and TranAD, Adam 1e-4 per window for ScatterAD, Adam 1e-3 for CNN-AE).
PCA-SPE: PCA keeping 95% of the variance of the flattened fit windows, squared reconstruction error.

- At most 50 epochs, batch 32 (ScatterAD: one window per update, as in its code).
- Early stopping on the checkpoint windows: after every epoch the mean checkpoint loss is computed
  (reconstruction MSE; ScatterAD: its mean anomaly score). Training stops after 10 epochs without improvement
  and the best epoch's weights are restored.
- Seeds 20270905, 20270913, 20270929 (NumPy and PyTorch).
- Window score: reconstruction MSE (CNN-AE: MAE, as in its code; ScatterAD: its anomaly score).

## Amendment 1 (before any run)

The source commit 79ae190 has no per-epoch callback in its trainers, which early stopping needs. The vendored
sources are taken from commit 09d81a4466668aa995d76446ae14c1d8e0c216bd of the same directory, which adds the
callback and leaves architectures, losses and optimisers unchanged. Tiếng Việt: dùng mã baseline ở commit
09d81a4 thay cho 79ae190 vì bản cũ không có callback theo epoch để dừng sớm; kiến trúc và optimizer không đổi.

## Amendment 2 (before any run): saved data for figures

The run also saves the partition with window RMS, example windows and mean log spectra per role before and after
preprocessing, and the parameter count of each model. `plot_baselines_eadp.py` draws, from saved outputs only,
F1 partition, F2 preprocessing example and spectra, F3 learning curves, F4 AUROC/pAUC/BA by model, F5 ROC
curves, F6 score distributions relative to the threshold, F7 score sequence of the best baseline by damage
state, F8 alarm rate per damage state, F9 run time against AUROC, each with a CSV of the plotted numbers.
Training, partition, metrics and the rule are unchanged. Tiếng Việt: lưu thêm dữ liệu để vẽ 9 hình (F1-F9) từ
kết quả đã lưu; không đổi huấn luyện, cách chia, chỉ số hay luật.

## Metrics

As in `eadp_split.py`: AUROC and pAUC up to FPR 0.05 for damage against healthy test windows, recall at FPR 10%
and 5%, threshold = 95th percentile (`higher`) of calibration scores, damage recall, healthy-test FPR and
balanced accuracy at that threshold, AUROC per damage state, Z24 state 08 alarm rate. Reported per seed and as
mean and standard deviation over seeds; best epoch and learning curves are saved.

## Rule

The **best baseline** is the model with the highest mean over the two bridges of its seed-mean AUROC; ties
within 0.005 are broken by mean BA. It is the model the next step tries to improve. No other ranking or
selection is made on these results.

## Tiếng Việt

**Mục đích:** train 7 baseline (PCA-SPE, LSTM-AE, TranAD, TimesNet, ModernTCN, ScatterAD, CNN-AE 1D) trên hai cầu với cùng một tiền xử lý, cùng cách chia EADP,
cùng ngân sách huấn luyện, 3 seed, để chọn baseline tốt nhất trước khi cải tiến.

**Tiền xử lý chung:** (1) cửa sổ 1.024 điểm không chồng nhau, khử xu hướng tuyến tính; (2) lọc thông dải Butterworth bậc 4 pha 0, 0,5-30 Hz; (3) chia mỗi
cửa sổ cho RMS của nó trên mọi kênh, để bỏ mức kích thích (thay đổi giữa các lần đo) mà vẫn giữ tỉ lệ năng lượng giữa các sensor; (4) z-score từng kênh
theo thống kê cửa sổ fit. TranAD giữ bước min-max của code gốc. Tiền xử lý này trùng `bandpass_rms`, đã cho TimesNet tốt nhất ở các lần chạy phát triển
trước (chọn sau khi xem các lần chạy đó, ghi rõ ở đây).

**Huấn luyện:** code gốc vendored (commit 79ae190) và `cnn_ae_1d.py`; tối đa 50 epoch, batch 32 (ScatterAD từng cửa sổ), dừng sớm khi loss trên cửa sổ
chọn epoch không giảm sau 10 epoch và khôi phục epoch tốt nhất; seed 20270905, 20270913, 20270929.

**Chỉ số:** như `eadp_split.py` (AUROC, pAUC, recall tại FPR 10%/5%, ngưỡng Q95 của calibration, recall, FPR, BA, AUROC theo trạng thái, báo động trạng thái 08).

**Luật:** baseline tốt nhất là model có trung bình AUROC (trung bình seed) trên hai cầu cao nhất; chênh dưới 0,005 thì xét BA. Đó là model sẽ được cải tiến ở
bước sau.
