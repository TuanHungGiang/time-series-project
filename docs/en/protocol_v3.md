# Evaluation protocol v3 (locked before the baseline runs)

The split audit (`benchmark_v2.py audit`) found that the HellBridge paper split takes healthy
test windows from the two healthy training recordings, with 54 of 80 directly adjacent to a
training window, while every damaged window comes from other recordings. The Z24 locked record
split shares no record or measurement day between training and test healthy data, but chose
each model's score direction from labelled validation records. Protocol v3 removes both issues.

## HellBridge: leave one healthy recording out

- Unit of independence: one recording (one measurement session). Each regime has two healthy
  recordings (UDS 01 and 02) and eight damaged recordings (DS1-DS8), on the 40 vertical AL channels.
- Windows: consecutive, non-overlapping 1,024 points (10.24 s at 100 Hz), linear detrend.
- Two folds per regime. The training recording is split in time: first 60% fit, one guard
  window, next 10% reference (early stopping and score scaling), one guard window, last 30%
  calibration (threshold).
- Test: every window of the other healthy recording (new session) and every window of the
  eight damaged recordings of the same regime.
- Primary regime P2_NM_Z (the regime of Svendsen et al. 2022); the other four regimes are
  secondary. The paper split is reported only as a secondary, comparable-to-literature result.

## Z24: locked record split, labels not used

- Unchanged record split: 24 healthy training records, 6 healthy validation records, 6 healthy
  and 126 damaged test records; one model per setup and excitation group on its stable channels.
- Within a training record: first 75% fit (minus one guard window), last 25% reference.
- Score direction is fixed: a higher score means more anomalous. Labelled validation damage is
  not used. Record score: median of its window scores after per-group scaling by the
  reference windows (log1p, median and robust scale).
- Threshold: 90th percentile of the six healthy validation records.

## Shared rules

- All preprocessing is per window or fitted on fit windows only. Variants: z-score;
  0.5-30 Hz band-pass; window RMS normalisation; band-pass then RMS.
- Neural models train for a fixed number of optimizer updates (default 1,000). Each update uses
  the whole fit set (at most 256 windows). TranAD is trained on whole mini-batches instead of the
  vendored one-window-at-a-time loop; `--tranad-per-sample` restores the original trainer.
  Held-out healthy loss is logged about 50 times per run.
- Optional input variants, each reported as its own preprocessing tag: (A) HellBridge training
  windows cut with a smaller stride inside the fit block (`--train-stride`; test windows never
  overlap); (B) session-like copies of healthy training windows with a smooth random spectral
  gain of about +-3 dB shared by all sensors and 20-40 dB white noise (`--augment`); (C) resampling
  every window after preprocessing (`--resample`).
- Primary metric: ROC AUC of damage against healthy test data. Reported with it: recall and
  healthy false-alarm rate at the calibration threshold, AUC per damage state, learning curves.
- No detector, threshold or preprocessing is chosen from test results.

## Tiếng Việt

Kiểm tra split cho thấy split theo paper của HellBridge lấy healthy test từ chính hai recording
dùng để train (54/80 cửa sổ nằm sát cửa sổ train), còn toàn bộ hư hỏng đến từ recording khác.
Split khóa của Z24 không chung record hay ngày đo, nhưng chọn hướng điểm bằng nhãn ở tập val.

**HellBridge:** giữ lại một recording healthy. Mỗi regime 2 fold. Recording train chia theo thời
gian: 60% đầu để fit, 1 cửa sổ đệm, 10% tham chiếu, 1 cửa sổ đệm, 30% cuối để đặt ngưỡng. Test là
toàn bộ recording healthy còn lại (buổi đo mới) và toàn bộ 8 recording hư hỏng cùng regime.
Regime chính P2_NM_Z; bốn regime còn lại là phụ; split theo paper chỉ là kết quả phụ.

**Z24:** giữ split khóa theo record, mỗi nhóm setup và kích thích một mô hình. Hướng điểm cố
định (điểm cao là bất thường), không dùng nhãn val. Điểm record là trung vị điểm cửa sổ sau khi
chuẩn hóa theo cửa sổ tham chiếu của nhóm. Ngưỡng là phân vị 90 của 6 record healthy val.

**Chung:** tiền xử lý theo từng cửa sổ hoặc chỉ fit trên dữ liệu fit; huấn luyện cố định số bước
cập nhật (mặc định 1.000), mỗi bước dùng toàn bộ dữ liệu fit (tối đa 256 cửa sổ); TranAD huấn luyện theo
batch thay vì từng cửa sổ (`--tranad-per-sample` để dùng lại cách gốc); chỉ số chính là AUC; không chọn gì theo kết quả test.
