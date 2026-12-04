# Manuscript CLMM-Net and matched baselines

Compare the original manuscript CLMM-Net, with the post-TimesBlock-2 adapter,
broadband residual whitening and the error-change term, with PCA-SPE, TranAD,
TimesNet, ModernTCN, ScatterAD and CNN-AE 1D. Use the 1,024-point protocol of
the prior matched band comparison. Fit all arms under the same manuscript
splits, channel sets and 0/10/30/50% mask schedule on both bridges.

Use seeds 20270905, 20270913 and 20270929 with a batch size of eight.
Neural baselines train for five epochs. CLMM and TimesNet share one five-epoch
backbone per fit group and seed. Train the CLMM adapter for eight additional
epochs with the backbone frozen. PCA-SPE is deterministic and fits once
per group. On complete input the original CLMM score equals TimesNet.

Keep the original validation score orientation on Z24. Aggregate both
CLMM tail variants at the record level before selecting the validation tail.
Fit thresholds on the matching-mask healthy validation set. HellBridge
development and test windows share source healthy recordings.

Average metrics over masks within seed, and report mean and sample SD
over seeds. Save raw mask metrics, per-seed metrics, CLMM-versus-TimesNet
differences, baseline ranks by AUC, and per-epoch train/healthy-reference
losses. The adapter validation loss is measured on fixed reference masks
and is used for logging only.

## Tiếng Việt

So sánh CLMM-Net của bản thảo với sáu baseline tại 1.024 điểm, ba seed,
cùng split và cùng mask mất 0/10/30/50% sensor trên cả hai cầu. TimesNet
và CLMM dùng chung backbone đã huấn luyện 5 epoch. Adapter CLMM tập thêm
8 epoch. Báo cáo mean ± SD và xuất CSV loss riêng cho backbone và adapter.

## Fifty-epoch training budget

The Kaggle launch for this budget uses at most 50 epochs for each neural
baseline and for CLMM's shared TimesNet backbone and separate adapter.
There is no epoch-wise training for PCA-SPE. Stop after 10 consecutive
epochs without lower healthy-reference validation loss and restore the
epoch with the lowest loss before validation-threshold calibration and
test scoring. All other split and mask rules stay in effect.

Baselines use their existing healthy-reference objectives. ScatterAD
uses its native objective. The adapter uses the mean observed-channel
MSE over fixed 10%, 30%, and 50% reference masks evaluated at the same
end-of-epoch weights. Export the epoch histories and the selected epoch
for every seed and fit group. This run uses a separate output directory
from the five-epoch experiment.

## Tiếng Việt · ngân sách 50 epoch

Mỗi baseline học sâu, backbone dùng chung và adapter CLMM chạy tối đa
50 epoch. Dừng sau 10 epoch liên tiếp không giảm healthy-validation
loss và khôi phục checkpoint loss thấp nhất. Adapter chọn theo trung
bình MSE trên các mask validation cố định ở mức 10%, 30% và 50%. PCA-SPE
fit một lần mỗi nhóm. Lưu loss và epoch được chọn theo cầu, nhóm và seed.
