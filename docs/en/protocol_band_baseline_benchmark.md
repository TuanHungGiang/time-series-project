# Band-whitened CLMM and matched baselines

Compare the frequency-band residual whitening detector with PCA-SPE, LSTM-AE,
TranAD, TimesNet, ModernTCN, ScatterAD and CNN-AE 1D using the same manuscript
splits and native 1,024-point windows. The clean and 10%, 30%, and 50% loss
conditions use the mask schedule from the standalone whitening experiment
(replicates 300–304). The existing Z24 validation score direction remains
per model. CLMM inherits the TimesNet direction, as in the standalone trial.
Match masks when calibrating thresholds. HellBridge healthy test windows and
development windows come from the same two source recordings.

Train each neural model for five epochs with batch size eight and seeds
20270905, 20270913, and 20270929. TimesNet and the CLMM head share a single
training run per group and seed. PCA-SPE is deterministic and is fitted once
per group. Loss CSVs include the training objective and healthy-reference
objective per epoch. PCA-SPE reports MSE once per group. For CLMM, the
training curve is the shared TimesNet curve, and the frequency-band whitening
statistics are fitted analytically from healthy data. ScatterAD logs its
native objective.

Average the metrics over paired masks within seed. Report seed mean and
sample SD of AUC, AP, balanced accuracy, recall, FPR, precision, F1 and recall
at the diagnostic FPR limit. PCA-SPE reports one fit. Save mask metrics,
seed metrics, loss CSVs, split/mask details and the resolved configuration.

## Tiếng Việt

So sánh CLMM whitening theo dải tần với bảy baseline trên cùng split, cửa sổ
1.024 điểm và mask 0%, 10%, 30% và 50%. Mỗi mô hình học sâu chạy 5 epoch
với ba seed. TimesNet và CLMM dùng chung đường loss. PCA-SPE fit một lần
mỗi nhóm. Báo cáo mean ± SD theo seed, sau khi lấy trung bình các mask trong
từng seed. Xuất CSV loss train và healthy validation, metric theo mask và seed.
