# Protocol: auxiliary sensor classification with nearest-neighbour scoring (locked before the run)

Every detector so far, learned or physics-based, treats a new healthy recording of HellBridge
as about as unusual as a damaged one (`NEGATIVE_RESULTS.md`). The closest field with the same
constraint, normal-only training that must generalise to unseen operating conditions, is
anomalous sound detection for machines (DCASE task 2, 2020-2025). Its best systems do not
reconstruct the input. They train a classifier on meta-labels of normal data with an
angular-margin loss and score a test sample by its cosine distance to the nearest normal
reference embedding (Giri et al. 2020; Wilkinghoff 2023, 2024; Wilkinghoff and Kurth 2024).
The meta-labels make the embedding organise by what stays fixed across conditions. This check
transfers that recipe to bridge vibration, with the sensor as the meta-label: the network must
recognise which sensor and which shaker regime a single-channel spectrum comes from, across
nine healthy recordings made on different days. That depends on where the sensor sits in the
mode shapes, which damage changes and excitation level does not.

No damage label is used for training, references, thresholds or choices.

## Data and layout (unchanged)

Layout of `multi_session.py`: five regimes, 40 vertical AL channels, first 60 windows of 1,024
points per recording, healthy roles fit/ref/cal/same in blocks of 12. Ten folds, each holding
out one healthy recording. Test: its 60 windows (new session) and every window of the eight
damaged recordings of its regime.

## Input (fixed now)

Per window and channel: Welch power spectrum (Hann, 512-point segments, 50% overlap, three
segments), bins from 0.5 to 30 Hz (151 bins), log10, minus its mean over bins (removes the
excitation level). One sample = one channel of one window.

## Model (fixed now)

- Encoder: three blocks of Conv1d (kernel 5, 32/64/128 channels), batch norm, ReLU, max pool 2;
  flatten (frequency position is kept); linear layer to a 128-dimensional embedding.
- Head: fixed AdaCos (Zhang et al. 2019): cosine logits with scale sqrt(2) log(C - 1), no margin
  or scale to tune. Classes: (regime, sensor) pairs present in the training pool.
- Training: AdamW, learning rate 1e-3, weight decay 1e-4, batch 256, 30 epochs, seed 20270905,
  fit windows of the pool only. CPU, deterministic.

## Scores and arms

Reference set: embeddings of the fit windows of the same (regime, sensor) class. Score of a
channel: 1 minus its largest cosine similarity to the reference set (kNN, k = 1). Score of a
window: mean over the 40 channels.

| Arm | Training pool | Score |
|---|---|---|
| `aux_knn` (primary) | nine other healthy recordings, classes (regime, sensor) | kNN cosine, k = 1 |
| `aux_center` | same model | 1 minus cosine to the class weight vector |
| `aux_knn_single` | the other healthy recording of the regime, classes = 40 sensors | kNN cosine, k = 1 |
| `spec_knn` | no training | kNN cosine on the input spectra |

Threshold: 95th percentile of the window scores of the calibration windows of the other healthy
recording of the held-out regime (the only references of that regime). Reported: damage AUC
against the new session and against same-session healthy windows, drift AUC (new session
against calibration), recall, false-alarm rate on the new session, sensor-classification
accuracy on calibration and new-session windows (healthy only).

## Decision rule

Comparator, as for the modal-feature check: TimesNet `single` (commit 751853d, same folds and
layout), mean damage AUC against the new session 0.567 over ten folds and 0.718 over the two
P2_NM_Z folds. `aux_knn` counts as an improvement if

1. its mean damage AUC against the new session over the ten folds is at least 0.617, and
2. its mean over the two P2_NM_Z folds is at least 0.718.

Other arms are ablations and do not change the verdict. A failure goes to `NEGATIVE_RESULTS.md`.
The split of the earlier papers (healthy test from the training recordings) is not used here.

## Amendment 1 (before any result)

Training and embedding may run on CUDA (`--device cuda`) to shorten the Kaggle run. On CUDA,
deterministic algorithms are requested with `warn_only`, so repeated runs can differ slightly
in the last digits. Data, model, schedule, scores, thresholds and the decision rule are
unchanged. No result of this check had been produced when this was written.

## Tiếng Việt

Mọi detector đến nay, học từ dữ liệu hay dựa trên vật lý, đều coi một recording healthy mới của
HellBridge lạ gần bằng recording hư hỏng. Lĩnh vực gần nhất có cùng ràng buộc (chỉ train trên dữ liệu
bình thường, phải tổng quát sang điều kiện chưa thấy) là phát hiện âm thanh bất thường của máy (DCASE task
2). Các hệ thống tốt nhất ở đó không tái tạo đầu vào: chúng train bộ phân loại trên nhãn phụ của dữ liệu
bình thường với hàm mất mát góc, rồi chấm điểm bằng khoảng cách cosine tới embedding bình thường gần nhất.
Phép thử này chuyển cách làm đó sang dao động cầu, với nhãn phụ là sensor: mạng phải nhận ra phổ một kênh
đến từ sensor nào và regime nào, trên chín recording healthy đo ở các ngày khác nhau. Điều này phụ thuộc vị
trí sensor trên dạng dao động, thứ mà hư hỏng làm thay đổi còn mức kích thích thì không. Không dùng nhãn hư hỏng.

**Đầu vào:** mỗi cửa sổ, mỗi kênh: phổ Welch (đoạn 512 điểm, chồng 50%), 0,5–30 Hz (151 bin), log10, trừ trung bình
theo tần số. **Model:** 3 khối Conv1d, embedding 128 chiều, đầu AdaCos cố định (không có tham số để chỉnh), lớp là cặp
(regime, sensor); AdamW 1e-3, batch 256, 30 epoch, seed 20270905, chạy CPU. **Điểm:** 1 trừ cosine lớn nhất tới
embedding cửa sổ fit cùng lớp (kNN, k = 1), trung bình 40 kênh. **Nhánh:** `aux_knn` (chính, chín recording), `aux_center`,
`aux_knn_single` (chỉ recording healthy còn lại của regime), `spec_knn` (không train). Ngưỡng là phân vị 95 của cửa sổ
calibration của recording healthy còn lại cùng regime.

**Luật quyết định:** như phép thử FDD, so với TimesNet `single` (0,567 trung bình 10 fold; 0,718 trên P2_NM_Z). `aux_knn`
là cải tiến nếu AUC hư hỏng so với buổi mới trung bình ≥ 0,617 **và** trung bình P2_NM_Z ≥ 0,718. Thất bại thì ghi vào
`NEGATIVE_RESULTS.md`. Không dùng split của các bài trước.

**Sửa đổi 1** (trước khi có bất kỳ kết quả nào): cho phép train và tính embedding trên CUDA (`--device cuda`) để chạy nhanh hơn trên
Kaggle. Trên GPU, kết quả giữa các lần chạy có thể lệch nhẹ ở chữ số cuối. Dữ liệu, model, lịch train, cách chấm điểm, ngưỡng và luật
quyết định giữ nguyên.
