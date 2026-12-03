# Protocol: spectral detectors on the data split of Le-Xuan et al. (EADP preprint) (locked before the run)

## Purpose

At the user's request the next comparisons use the data partition of the EADP preprint (Le-Xuan et al., submitted
to Elsevier, `main.pdf`) instead of the held-out healthy session folds. Only the partition is taken from that
paper: which acquisitions and which time segments are used for fitting, checkpoint selection, threshold
calibration and healthy testing. Its preprocessing (power shares, VMD, band-pooled FDD), its detectors and its
threshold method (RSA with a conformal quantile) are not used. This step measures where the retained detectors
stand on that partition before any further change to the model.

## Partition

**Z24** (five reference channels R1V, R2V, R2L, R2T, R3V; ambient excitation `avt`). Healthy acquisitions are
state 01 only:

| Role | Acquisitions |
|---|---|
| fit | state 01, setups 1-4 |
| checkpoint (`ref`) | state 01, setup 5 |
| calibration (`cal`) | state 01, setups 6-7 |
| healthy test | state 01, setups 8-9 |
| damage test | states 03-07 and 09-17, all nine setups |
| reported apart | state 08 (pier returned to its original level), alarm rate only |

State 02 is not in the manifest and is not used. Deviation from the paper: our windows are the first 60
non-overlapping 1,024-point windows of each record (linear detrend), not 60 s windows with a 10 s step.

**HellBridge** (75 channels of `axis_compare.py`; regime P2_NM_Z, shaker at position 2, vertical random noise:
UDS 01, UDS 02, DS1-DS8). Every non-overlapping 1,024-point window of each recording (92 or 93), linear detrend.
Active windows: array RMS at least 0.6 times the median array RMS of the first 70% of the windows of the two UDS
recordings (healthy data only); the gate applies to all recordings. Each UDS recording's active windows are split
in time order: first 70% fit, next 10% `ref`, next 10% `cal`, last 10% healthy test. Damage test: all active
windows of DS1-DS8. Deviation: the paper uses 15 s windows and excludes 44 early evaluation windows; we exclude
none.

## Detectors

Spectral input of `cross_spectral.py` and `pair_mask_detector.py` (Welch 256 points, 15 bands of 5 bins,
0.5-30 Hz); all statistics from fit windows.

| Arm | Detector |
|---|---|
| `pca_relative` | PCA-SPE (95% variance) on the relative log spectrum, as in `cross_spectral.py` |
| `pca_pairs` | PCA-SPE on pair log-power differences + complex coherency, equal block weights (`pair_mask_detector.py`; Z24 10 pairs, HellBridge 167 power and 17 phase pairs) |
| `spectral_autoencoder` | two-branch denoising autoencoder of `spectral_autoencoder.py` (commit 40cdc55) on the same two blocks, unchanged: width 128, noise 0.05, 50 epochs, AdamW 1e-3, seed 20270905 (one seed), epoch chosen on `ref` |

## Metrics

Damage against healthy test windows: AUROC, standardised partial AUROC up to FPR 0.05 (McClish), recall at
FPR 10% and 5% on the healthy test windows. Threshold: 95th percentile (`method="higher"`) of `cal` scores;
at that threshold damage recall, healthy-test FPR and balanced accuracy BA = (recall + 1 - FPR) / 2. AUROC by
damage state; Z24 state 08 alarm rate. Interval: 5,000 bootstrap resamples of windows within each acquisition
(seed 20270905) for the AUROC differences named in the rules. Every window score is saved.

## Rules

1. **Baseline on this partition.** `pca_relative` is the reference; its numbers are reported as they come.
2. **Feature gain.** `pca_pairs` improves on `pca_relative` if its AUROC is at least 0.03 higher on Z24, not
   lower on HellBridge, and its BA is not lower on either bridge.
3. **Autoencoder as main model (non-inferiority).** `spectral_autoencoder` may be presented as the main model if
   its AUROC is at most 0.01 below `pca_pairs` on both bridges and its BA is at most 0.02 below. Otherwise the
   matched PCA stays the better detector and is reported as such. `pca_pairs` is always reported.

One partition and one seed: a pass is a statement about this split only. Failures go to `NEGATIVE_RESULTS.md`.

## Tiếng Việt

**Mục đích:** theo yêu cầu, dùng cách chia dữ liệu của bài EADP (Le-Xuan và cộng sự). Chỉ lấy cách chia (acquisition và đoạn thời gian nào để fit,
chọn epoch, đặt ngưỡng, test healthy); không dùng tiền xử lý, detector hay cách đặt ngưỡng của bài.

**Cách chia:** Z24 (5 kênh tham chiếu, AVT, healthy chỉ trạng thái 01): fit setup 1-4, chọn epoch setup 5, ngưỡng setup 6-7, test healthy setup 8-9,
hư hỏng trạng thái 03-07 và 09-17; trạng thái 08 báo riêng tỉ lệ báo động. HellBridge (75 kênh, P2_NM_Z): bỏ cửa sổ không kích thích (RMS < 0,6 trung
vị healthy), mỗi recording UDS chia theo thời gian 70% fit, 10% chọn epoch, 10% ngưỡng, 10% cuối test healthy; hư hỏng là DS1-DS8. Cửa sổ 1.024 điểm
không chồng nhau (khác bài).

**Nhánh:** `pca_relative`, `pca_pairs` (PCA trên chênh lệch log công suất theo cặp + coherency phức), `spectral_autoencoder` (giữ nguyên commit 40cdc55, 1 seed).

**Chỉ số:** AUROC, pAUC đến FPR 0,05, recall tại FPR 10% và 5%, ngưỡng Q95 của `cal`, recall, FPR, BA; khoảng bootstrap theo cửa sổ trong từng acquisition.

**Luật:** (1) `pca_relative` là mốc. (2) `pca_pairs` hơn mốc nếu AUROC Z24 ≥ +0,03, không thấp hơn trên HellBridge, BA không thấp hơn. (3) Autoencoder được
trình bày là model chính nếu AUROC không thấp hơn `pca_pairs` quá 0,01 trên cả hai cầu và BA không thấp hơn quá 0,02; `pca_pairs` luôn được báo cáo.
Một split, một seed: kết luận chỉ cho split này.
