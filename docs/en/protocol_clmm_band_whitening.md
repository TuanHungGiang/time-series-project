# Protocol for frequency-band residual whitening

## Question

Does fitting a healthy residual metric separately by frequency band improve Z24
ranking under 30% and 50% channel loss while retaining HellBridge performance?
The manuscript comparison uses 1,024 samples, five mask replicates and a five-epoch
TimesNet. At 30% and 50% loss, CLMM-Net on Z24 is below the LSTM-AE means 0.865
and 0.8825. The original whitening applies one broadband metric. Band-specific
metrics test whether changes near resonances are diluted by broadband aggregation.

## Arms and protocol

- `timesnet_native`: observed-channel log-MSE with the existing reference scaling.
- `e_native`: original broadband healthy-whitened score on the same reconstruction.
- `band_diagonal`: frequency-band energies with healthy per-channel power scaling.
- `band_whitened`: frequency-band energies with the same scaling plus a
  healthy cross-channel metric for each band.

All arms reuse one fitted TimesNet per group and seed. Data, healthy fit and
reference, test records/windows, 1,024 points, batch 8, 5 epochs, and the 0/10/30/50%
shared masks (300–304) follow the manuscript. Z24 uses 8 windows per record, the
existing median aggregation, and one common orientation from the native clean
validation AUC. HellBridge uses the upper tail. As in the manuscript, Q90 on
healthy Z24 calibration and the rank cutoff for nominal FPR 5% on HellBridge
are computed under the matching mask. The HellBridge split shares the two
healthy source recordings across development and test.

Apply a Hann taper to 256-point residual segments with 128-point stride and
center each segment. Assign Fourier bins to [0.5,6), [6,12), [12,20), [20,30)
and [30,50.1) Hz. In each band normalize coefficients by the healthy fit RMS
per observed channel. For the full metric, combine the real and imaginary
second moments, shrink toward identity with coefficient 0.5 and apply the
resulting Cholesky solve to both components. Both new scores equally average
the log energies over bands and use the same healthy reference normalization.
Fit separate statistics for each mask using fit and reference data only.

Run one seed (20270905) first, then optionally repeat on seeds 20270913 and
20270929 without changing the definition, bands or shrinkage. Report paired
changes against the same weights, and show published draft-table means in a
separate context table. The one-seed screen does not support a claim against
the older three-seed averages. For a three-seed trial, the target is to exceed
the fixed Z24 AUC references at 30% and 50% and maintain HellBridge within
0.01 AUC of broadband whitening at both levels, while reporting diagnostic
recall at the existing FPR bounds. A gain shared with the diagonal arm is
evidence for the bandwise score rather than the cross-channel metric.

Every epoch logs training MSE and healthy-reference MSE to CSV. Validation
logging leaves the fixed five-epoch training and checkpoint unchanged.
The four scoring arms share that training curve.

## Tiếng Việt

Thử whitening phần dư riêng theo dải tần trên cùng TimesNet, split và mask.
Đối chứng gồm MSE gốc, whitening toàn dải và chuẩn hóa từng kênh theo dải.
Dùng một cấu hình chung trên hai cầu. Lượt đầu chạy một seed, lượt xác nhận
chạy đúng ba seed và đối chiếu AUROC với các mốc Z24 đã có. Báo cáo thêm BA,
FPR, recall ở ngưỡng validation và recall đọc trên ROC tại giới hạn FPR cũ.
Giá trị 3 seed từ bản thảo nằm trong bảng đối chiếu riêng, bên cạnh chênh lệch
ghép cặp tính trực tiếp từ lượt chạy mới. CSV lưu MSE train và healthy
reference của TimesNet theo epoch, dùng chung cho bốn cách chấm điểm.
