# Healthy-fitted reconstruction shrinkage

The previous paired run showed that CLMM trails LSTM-AE in Z24 AUC at
30% and 50% loss. Test whether retaining some observed spectral energy
when subtracting the TimesNet prediction helps close that gap.

For each sensor, mask and frequency band, compute positive alignment
a = max(0, mean(Re(X conj(Y)))) on healthy fit observations X and
predictions Y. With powers P_x and P_y, multiply the constrained
least-squares coefficient min(1, a / P_y) by the positive squared
alignment a² / (P_x P_y), clipped to one. The score whitens the new
spectral residual X - alpha Y with the existing bandwise energy
definition. A perfectly aligned equal-power prediction keeps the
original residual. A prediction with zero alignment leaves the
observed spectrum in the residual. The healthy fit and reference sides
respectively estimate whitening matrices and score location/scale.
The same formula runs on both bridges and at every mask level.

Follow the prior matched 1,024-point protocol with the same split,
seeds, five epochs, mask IDs and thresholds. Z24 keeps the existing
validation-only TimesNet score orientation. Compare the three heads on
one shared TimesNet per group and seed. The best baseline AUC values
at each condition come from notebook (60), rounded to four decimals.
These saved baseline results are contextual comparisons. Direct paired
differences against the previous CLMM head and TimesNet are computed
from the new run. Report thresholded recall and FPR and diagnostic
recall alongside AUC. The two bridges have already informed development.

## Tiếng Việt

Thử giảm mức trừ phổ dự đoán ở dải mà dự đoán thiếu tương hợp với tín
hiệu healthy. Giữ công thức chung cho hai cầu, cùng split, mask, seed
và backbone. So AUC với baseline mạnh nhất của notebook (60) ở từng
mức mất sensor, đồng thời tính chênh lệch ghép cặp với CLMM cũ và
TimesNet trên từng seed. Xuất loss và các chỉ số ở ngưỡng hiệu chỉnh.
