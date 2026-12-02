# Protocol: session-invariant training (locked before the run)

Under protocol v3 every published baseline treats a new healthy session as anomalous:
TimesNet separates the held-out healthy recording from its calibration windows with AUC about
0.83, and input changes (overlapping windows, augmentation, resampling) did not lower that drift.
This check asks whether training on many healthy sessions *and* forcing the encoder to discard
session identity reduces the drift, and whether damage detection on a new session improves.

## Model and arms

TimesNet (vendored THUML source, commit 09d81a4 of `research/mdr_shm_kaggle`, unchanged
configuration), bandpass_rms preprocessing, per-channel z-score fitted on the fit windows,
1,000 optimizer updates, batch = whole fit set capped at 256, AdamW 1e-3, seed 20270905.
Score: mean squared reconstruction error per window.

| Arm | Training pool | Extra training terms |
|---|---|---|
| `single` | the other healthy recording of the held-out recording's regime | none |
| `pooled` | all nine other healthy recordings | none |
| `invariant` | all nine other healthy recordings | session-adversarial head + cross-session MixStyle |

`invariant` adds, with values fixed now and not tuned:

- a session classifier (MLP 128-64-sessions) on the time mean and standard deviation of the
  last TimesNet encoder layer, connected through gradient reversal; weight ramps from 0 to
  `lambda = 0.05` with the DANN schedule `2 / (1 + exp(-10 p)) - 1`;
- MixStyle after each TimesBlock during training (probability 0.5, Beta(0.1, 0.1)), mixing
  feature statistics with a window from a different session of the same batch.

Session labels are recording (HellBridge) or record (Z24) identities of healthy training data.
Damage labels are never used for training, thresholds or choices.

## HellBridge (primary)

Layout of `multi_session.py`: every recording of the five regimes on the 40 vertical AL
channels, first 60 windows of 1,024 points. Healthy windows cycle in blocks of 12: 5 fit,
1 reference, 2 calibration, 4 same-session test. Ten folds, each holding out one healthy
recording. Test: all 60 windows of the held-out recording (new session) and every window of the
eight damaged recordings of its regime. Threshold: 95th percentile of the pool's calibration windows.

## Z24 (secondary)

Locked record split and scoring of protocol v3 (per setup and excitation group, record median
of reference-scaled window scores, threshold at Q90 of the six healthy validation records).
Arms `pooled` (the v3 baseline) and `invariant`, with each training record as one session.

## Decision rule

Pooled over the ten HellBridge folds:

1. **Primary (healthy data only):** mean drift AUC (new session against calibration windows)
   of `invariant` is at least 0.10 lower than that of `pooled`.
2. **Secondary:** mean damage AUC against the new session of `invariant` is at least 0.03 higher
   than `pooled`, and mean new-session false-alarm rate is lower.

The method counts as an improvement only if both hold. Z24 is reported as a replication
(same direction of both quantities) and does not change the HellBridge verdict. One seed:
differences below the rule's margins are treated as no effect. A failed check goes to
`NEGATIVE_RESULTS.md`.

## Amendment 1 (before any HellBridge result was seen)

The first Kaggle run (commit d0ea780) was stopped after about 80 minutes: each pooled TimesNet
model with 225 windows per update needed about 30 minutes, so the ten folds would have taken
about seven hours. Only two `single` HellBridge folds had finished and no HellBridge or Z24
result was inspected. Changes, applied to every arm alike:

- batch of 64 windows per update instead of the whole fit set (`--batch-cap 64`), still 1,000 updates;
- fp16 autocast with gradient scaling on CUDA (`--amp`); a run falls back to fp32 if the first step fails;
- HellBridge only. The Z24 part is dropped from this check because each Z24 group model is trained
  on one or two records (24 training records over 18 groups), so the session terms have at most two
  sessions to work with. Z24 moves to a separate protocol (v3.1) with one model per excitation on
  the five reference channels.

The decision rule is unchanged.

## Tiếng Việt

Theo protocol v3, mọi baseline đều coi buổi healthy mới là bất thường (TimesNet tách recording
healthy giữ lại khỏi cửa sổ calibration với AUC khoảng 0,83), và các thay đổi đầu vào không làm
giảm độ trôi này. Phép thử này hỏi: train trên nhiều buổi healthy **và** ép encoder bỏ thông tin
buổi đo thì độ trôi có giảm, và phát hiện hư hỏng trên buổi mới có tốt hơn không.

**Model:** TimesNet gốc, bandpass_rms, 1.000 bước, seed 20270905. Ba nhánh: `single` (chỉ recording
healthy cùng regime còn lại), `pooled` (chín recording healthy còn lại), `invariant` (như `pooled`
cộng nhánh đối kháng phân loại buổi đo qua gradient reversal, `lambda = 0,05` tăng dần theo lịch
DANN, và MixStyle giữa các buổi sau mỗi TimesBlock, xác suất 0,5, Beta(0,1; 0,1)). Các giá trị cố
định từ bây giờ, không chỉnh. Nhãn buổi đo là định danh recording/record healthy; không dùng
nhãn hư hỏng.

**HellBridge (chính):** bố cục của `multi_session.py`, 60 cửa sổ đầu mỗi recording, 10 fold mỗi fold
giữ lại một recording healthy. Test là 60 cửa sổ của recording giữ lại và toàn bộ 8 recording hư
hỏng cùng regime. Ngưỡng là phân vị 95 của cửa sổ calibration trong tập train.

**Z24 (phụ):** split và cách chấm điểm của protocol v3, nhánh `pooled` và `invariant`, mỗi record train là một buổi.

**Luật quyết định** (trung bình 10 fold HellBridge): (1) chính, chỉ dùng healthy: AUC trôi của
`invariant` thấp hơn `pooled` ít nhất 0,10; (2) phụ: AUC hư hỏng so với buổi mới cao hơn ít nhất
0,03 và FPR buổi mới thấp hơn. Chỉ tính là cải tiến khi cả hai đạt. Z24 là kiểm chứng lặp lại, không
đổi kết luận HellBridge. Thất bại thì ghi vào `NEGATIVE_RESULTS.md`.

**Sửa đổi 1** (trước khi xem bất kỳ kết quả HellBridge nào): lượt chạy đầu (commit d0ea780) bị dừng sau
khoảng 80 phút vì mỗi model pooled 225 cửa sổ mỗi bước mất khoảng 30 phút. Mới xong 2 fold `single`, chưa xem
kết quả nào. Thay đổi áp dụng như nhau cho mọi nhánh: batch 64 cửa sổ mỗi bước (vẫn 1.000 bước); fp16 trên
CUDA (`--amp`), tự quay về fp32 nếu bước đầu lỗi; chỉ chạy HellBridge, vì mỗi model Z24 chỉ có 1–2 record nên
các thành phần buổi đo không có tác dụng; Z24 chuyển sang protocol v3.1 (mỗi kiểu kích thích một model trên 5
kênh tham chiếu). Luật quyết định giữ nguyên.
