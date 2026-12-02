# Protocol: modal features with outlier analysis (locked before the run)

Every learned detector so far has failed on the same point: on HellBridge, differences between
healthy sessions look like damage to a model trained on healthy data, and teaching the model to
ignore session differences also removed damage (`NEGATIVE_RESULTS.md`, session-invariant training).
Damage changes stiffness, so it should move natural frequencies and mode shapes, while a change of
excitation level or spectrum should not. This check combines three established methods:

1. **Frequency domain decomposition** (Brincker, Zhang and Andersen 2001): per window, the
   cross-spectral matrix of the 40 channels and its first singular value and vector per frequency.
2. **Outlier analysis with the Mahalanobis squared distance** (Worden, Manson and Fieller 2000),
   with Ledoit-Wolf shrinkage of the healthy covariance.
3. **PCA removal of environmental and operational variation** (Yan, Kerschen, De Boe and Golinval
   2005): leading principal directions of pooled healthy features are treated as benign variation
   and removed before the distance.

No neural network is trained, so the result is deterministic and needs no seeds.

## Features (fixed now)

- Windows: layout of `multi_session.py` (all five regimes, 40 vertical AL channels, first 60
  windows of 1,024 points per recording, healthy roles fit/ref/cal/same in blocks of 12).
- Per window: Hann segments of 256 points with 50% overlap (seven segments), one-sided FFT,
  first singular value s1(f) and vector u1(f) of the segment-by-channel snapshot matrix at each
  frequency between 0.5 and 30 Hz.
- Reference peaks from the fit windows of the training pool only: the eight most prominent peaks of
  the mean log s1 spectrum, at least three bins apart.
- Per window and peak (band of +-2 bins around the reference peak): s1-weighted frequency centroid,
  and the mode shape u1 at the bin with the largest s1, divided by its entry at the reference sensor
  (the sensor with the largest mean magnitude at that peak in the fit windows), real part.
  Amplitude (s1 level) is excluded. Each feature is standardised with the fit mean and deviation.

## Arms

| Arm | Pool | Score |
|---|---|---|
| `single_maha` (primary) | the other healthy recording of the regime | Mahalanobis, Ledoit-Wolf |
| `single_freq` | same | Mahalanobis on the eight frequencies only |
| `single_shape` | same | Mahalanobis on the mode shapes only |
| `pooled_maha` | the nine other healthy recordings | Mahalanobis, Ledoit-Wolf |
| `pooled_eov` | the nine other healthy recordings | Mahalanobis after removing the fewest leading principal components that explain at least 50% of healthy variance |

Threshold: 95th percentile of the pool's calibration windows. Test: all 60 windows of the held-out
healthy recording and every window of the eight damaged recordings of its regime. Ten folds.

## Decision rule

Comparator: TimesNet `single` from the session-invariant run (commit 751853d, same folds and
layout): mean damage AUC against the new session 0.567 over ten folds and 0.718 over the two
P2_NM_Z folds. `single_maha` counts as an improvement if

1. its mean damage AUC against the new session over the ten folds is at least 0.617, and
2. its mean over the two P2_NM_Z folds is at least 0.718.

The other arms are reported as ablations and do not change the verdict. A failed check goes to
`NEGATIVE_RESULTS.md`.

## Tiếng Việt

Mọi detector học từ dữ liệu đều vướng cùng một điểm: trên HellBridge, khác biệt giữa các buổi healthy
trông giống hư hỏng, và ép model bỏ qua khác biệt buổi đo thì cũng bỏ luôn hư hỏng. Hư hỏng làm đổi độ
cứng nên phải làm dịch tần số riêng và dạng dao động, còn thay đổi mức hay phổ kích thích thì không. Phép
thử kết hợp ba phương pháp đã công bố: FDD (Brincker và cộng sự 2001), phân tích ngoại lai bằng khoảng cách
Mahalanobis (Worden và cộng sự 2000, co Ledoit-Wolf), và loại biến động môi trường bằng PCA (Yan và cộng sự
2005). Không train mạng nơ-ron, kết quả xác định, không cần seed.

**Đặc trưng:** bố cục `multi_session.py`. Mỗi cửa sổ: đoạn Hann 256 điểm chồng 50% (7 đoạn), giá trị và vector
kỳ dị thứ nhất theo tần số 0,5–30 Hz. 8 đỉnh tham chiếu lấy từ cửa sổ fit của tập train. Mỗi đỉnh (dải ±2 bin):
tần số trọng tâm theo s1, và dạng dao động tại bin có s1 lớn nhất, chia cho sensor tham chiếu, lấy phần thực.
Không dùng biên độ. Chuẩn hóa theo cửa sổ fit.

**Nhánh:** `single_maha` (chính), `single_freq`, `single_shape`, `pooled_maha`, `pooled_eov` (bỏ ít thành phần chính
nhất giải thích ≥ 50% phương sai healthy). Ngưỡng là phân vị 95 của calibration. 10 fold.

**Luật quyết định:** so với TimesNet `single` cùng fold (0,567 trung bình 10 fold, 0,718 trên P2_NM_Z),
`single_maha` là cải tiến nếu AUC hư hỏng trung bình ≥ 0,617 **và** trung bình P2_NM_Z ≥ 0,718. Các nhánh khác là
ablation, không đổi kết luận. Thất bại thì ghi vào `NEGATIVE_RESULTS.md`.
