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
