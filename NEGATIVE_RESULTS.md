# Negative results

Variants that did not meet their stated purpose. Entries are kept, not deleted.

## Whitened residual head as a sensor-loss remedy

- Code: `src/clmm_timesnet/step0_sanity.py` (`whitening`, `report`), commit `98e0cb4`.
- Setup: CLMM diagonal and whitened residual heads, both fitted for the empty mask, masks 300–304, seeds 20270905, 20270913 and 20270929.
- Result: on HellBridge the whitened head led the diagonal head by 0.056 AUC with no sensor missing and by 0.050 at 50% loss. The gap did not grow with loss. On Z24 the two heads differed by at most 0.004.
- Reading: the HellBridge gain is a general scoring difference, not robustness to sensor loss.

## Sensor-set detector with cross-sensor prediction (v1)

- Code: `src/clmm_timesnet/sensor_set_detector.py`, commit `087450c`.
- Setup: HellBridge P2_NM_Z, seed 20270905, masks 300–304. Missing sensors were left out of attention, and each present sensor was predicted from the other present sensors.
- Result: AUC 0.459 with no sensor missing and 0.458 at 50% loss. Native TimesNet gave 0.809 on the same seed.
- Reading: the detector did not separate damage from healthy windows, so the flat AUC under loss carries no robustness evidence. Cross-sensor prediction is the likely cause, since it only reacts to changed relations between sensors. No setting was tuned on test windows afterwards.

## Tiếng Việt

Các biến thể không đạt mục tiêu đã nêu. Giữ lại, không xóa.

**Đầu whitening như cách chịu mất sensor** (commit `98e0cb4`, 3 seed, mask 300–304). Trên HellBridge, whitening hơn đầu đường chéo 0,056 AUC khi đủ sensor và 0,050 khi mất 50%. Khoảng cách không tăng khi mất nhiều hơn. Trên Z24 hai đầu chênh nhau tối đa 0,004. Lợi thế trên HellBridge là khác biệt chung về cách chấm điểm, không phải khả năng chịu mất sensor.

**Detector sensor-set dự đoán chéo (v1)** (commit `087450c`, seed 20270905, mask 300–304). AUC 0,459 khi đủ sensor và 0,458 khi mất 50%, trong khi TimesNet cùng seed đạt 0,809. Detector không phân biệt được damage và healthy, nên AUC phẳng không chứng minh được độ bền. Nguyên nhân có thể là dự đoán chéo chỉ phản ứng khi quan hệ giữa các sensor thay đổi. Không chỉnh tham số nào theo cửa sổ test sau đó.
