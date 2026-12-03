# Manuscript comparison of training budgets

Run the seven existing baselines (PCA-SPE, LSTM-AE, TranAD, TimesNet, ModernTCN,
ScatterAD and CNN-AE 1D), the manuscript CLMM-Net and the latest bandwise
whitening head under the native 1,024-point protocol. The 0/10/30/50% masks,
healthy fit/reference/calibration allocations, batch size eight, and original
scoring rules are shared. Z24 uses 8 windows and median record scores.
HellBridge uses the manuscript P2_NM_Z split and 40 vertical sensors. Healthy
test windows share source recordings with development.

Each neural model uses one trajectory. Compare the weights at epoch 5 with
the weights yielding the lowest healthy-reference objective among epochs
5 through 50, stopping after 10 epochs with no improvement after epoch 5.
The selected checkpoint can be epoch 5. ScatterAD uses its own loss on
reference windows with a protected RNG stream. The other networks select on
their reconstruction MSE. Scoring follows the manuscript, including
CNN-AE MAE and observed-channel MSE for TimesNet. PCA-SPE fits once.

The CLMM heads share both TimesNet checkpoints. Train the paper adapter for
8 epochs per distinct backbone. Repeat the healthy-only residual reference
and whitening fit for each checkpoint and mask. The bandwise version uses
the frozen backbone with the bandwise whitening head defined in
`protocol_clmm_band_whitening.md`.

For Z24, the native score orientation of each model is selected once on
labeled clean validation using its epoch-5 scores and fixed across the two
checkpoints. Both CLMM heads inherit that TimesNet direction. HellBridge
uses the upper tail. Thresholds are calibrated on matching-mask healthy
validation separately per checkpoint, with Z24 Q90 and HellBridge rank at
nominal FPR 5%. AUC, AP, BA, recall, FPR, precision, F1 and diagnostic recall
are averaged over the matched masks within each seed. Report sample SD
across seeds and paired changes across the two budgets. The initial
Kaggle run uses one seed (20270905), with the existing three-seed set
(20270905, 20270913 and 20270929) available for a paired follow-up.

The runner exports baseline train/healthy-reference objectives and selected epochs. PCA has one loss row per fit group. Paper CLMM adapter train and reference MSE are recorded per epoch and loss rate on fixed masks of the healthy reference windows. Reference losses are logged only, with no effect on adapter training or selection. Band whitening shares the TimesNet training curve. Export-only mode reads completed and partial files and can recover the losses already saved by earlier versions.

## Tiếng Việt

Chạy đủ bảy baseline, CLMM-Net trong bài và CLMM whitening theo dải tần
trên cùng dữ liệu 1.024 điểm, split và mask. So checkpoint cuối epoch 5
với checkpoint có loss thấp nhất trên healthy reference từ epoch 5 đến
50. Dừng sau 10 epoch liên tiếp không cải thiện. PCA-SPE fit một lần,
adapter của CLMM-Net tập 8 epoch cho mỗi backbone khác nhau. Báo cáo log
train/validation, metric theo seed và hiệu số ghép cặp giữa hai ngân sách.
