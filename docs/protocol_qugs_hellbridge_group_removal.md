# QUGS A and HellBridge whole-group sensor removal (q1360-group-removal-v1)

## English

### Question
Which group of sensors, when removed entirely, lowers damage detection most for each model, and does CLMM Local Scan keep its detection when a whole group is lost? A post-hoc regression on the q1350 masks suggested group effects, but no q1350 mask removed most groups entirely. This run removes each group directly and compares it with random masks of the same size.

### Fixed before running
- Data, windows, splits, preprocessing, healthy development, seeds, and training settings follow [q1350](protocol_qugs_hellbridge_observed_sensors.md): QUGS A time blocks and HellBridge P2_NM_Z, 1,024-point windows, ten seeds (20270905 to 20280103), batch 48, at most 50 epochs, patience 10.
- Models: CLMM Local Scan (proposed), TimesNet, TranAD, ModernTCN, CNN-AE 1D, ScatterAD, and PCA-SPE. Relative Energy is not part of this study, because it is a training-free energy statistic rather than a reconstruction detector. Its q1350 results remain in that run.
- Training (amended before any run): the q1350 runner saves weights but has no loader, so every model is retrained with the q1350 seeds and settings through the same training code. Each model is fitted once per seed. Masks act only at test time, so no model is fitted again for a mask. Complete-input AUC is compared with q1350 as a reproducibility check.
- Groups are fixed in [sensor_groups_q1360.json](../configs/experiments/sensor_groups_q1360.json), using healthy fit data or the instrumentation drawing only:
  - HellBridge: ten deck sections S1–S10 of four sensors each. Healthy-correlation clustering with K=10 reproduces these sections exactly.
  - QUGS: six healthy-correlation clusters C1–C6 (primary). Six contiguous index blocks B1–B6 of five channels serve as a layout-agnostic control grouping.
- Scoring: observed-channel scores as in q1350. The primary policy is the healthy-only two-tail view; same-mask and clean-frozen thresholds are also reported.

### Conditions
1. Complete input.
2. Leave one group out: every group in every grouping (HellBridge 10, QUGS 6 + 6).
3. Region loss: pairs of groups (HellBridge 9 adjacent section pairs; QUGS all 15 cluster pairs).
4. Size-matched random controls: 20 masks for each distinct removal size in conditions 2 and 3. Each fresh random permutation of the channels is cut into consecutive blocks of that size, and leftover channels are discarded, so channels are removed nearly equally often. Masks identical to a group, a pair or an earlier control are skipped. The masks are shared across seeds.

### Endpoints
For model m, seed s and group g, the drop is Δ = AUC(complete) − AUC(group removed). The size-matched control drop Δ_rand(n) is the mean over the 20 random masks of the same size n.

- **E1, excess drop:** E_g = Δ_g − Δ_rand(n_g), per seed. Report the mean and sample SD over seeds, an exact sign-flip test over the ten seeds, and Benjamini–Hochberg q within model × dataset × grouping. A group "matters" only if q < 0.05 and E_g > 0 in at least 8 of 10 seeds.
- **E2, most influential group:** the argmax of the seed-mean E_g, with its seed-bootstrap probability (1,000 resamples).
- **E3, worst-group retention:** R_worst = min_g (AUC_g − 0.5)/(AUC_complete − 0.5). Report the paired difference CLMM Local Scan − TimesNet over seeds.
- **E4, region loss:** E for group pairs. Also report the interaction E_pair − (E_g1 + E_g2): positive means losing a whole region costs more than its parts.
- **E5, agreement:** Spearman correlation of E_g across models, and whether the pre-stated expectations in the config hold (largest TimesNet group C5/C6 on QUGS and S8/S3/S2 on HellBridge; no CLMM Local Scan group with q < 0.05).
- **Secondary:** recall and FPR at the healthy thresholds, recall at FPR ≤ 5%, and per-damage-state AUC.

### Diagnostic for AUC rising after sensor loss
In q1350, the AUC of CLMM Local Scan increased after small losses. For every mask, report the median change from complete input of the two-tail score, separately for healthy test windows and damaged test windows. This shows whether a rise comes from healthy scores falling or damaged scores rising. It is a descriptive check and changes no score.

### Rules
- Test labels are used only for metrics. Groups, masks, thresholds, endpoints and decision rules are not changed after the results are seen.
- Results that contradict the expectations, or a CLMM Local Scan group with a significant excess drop, are recorded in NEGATIVE_RESULTS.md (EN+VI).
- Experiments run on Kaggle; local runs are smoke tests only.
- Outputs: masks with group labels, per-seed metrics for every mask and policy, endpoint tables E1–E5, per-window scores, the score-shift diagnostic, and heatmap and bar figures (model × group).

## Tiếng Việt

### Câu hỏi
Bỏ trọn nhóm sensor nào thì khả năng phát hiện hư hỏng của từng mô hình giảm mạnh nhất? CLMM Local Scan có giữ được khả năng phát hiện khi mất cả một nhóm không? Hồi quy hậu kiểm trên các mask của q1350 đã gợi ý có hiệu ứng theo nhóm, nhưng không mask nào của q1350 bỏ trọn phần lớn các nhóm. Lần chạy này bỏ trực tiếp từng nhóm và so với mask ngẫu nhiên cùng số sensor.

### Cố định trước khi chạy
- Dữ liệu, cửa sổ, split, tiền xử lý, phần phát triển healthy, seed và cấu hình huấn luyện giữ như [q1350](protocol_qugs_hellbridge_observed_sensors.md): QUGS A chia theo khối thời gian và HellBridge P2_NM_Z, cửa sổ 1.024 điểm, 10 seed (20270905 đến 20280103), batch 48, tối đa 50 epoch, patience 10.
- Mô hình: CLMM Local Scan (đề xuất), TimesNet, TranAD, ModernTCN, CNN-AE 1D, ScatterAD và PCA-SPE. Relative Energy không thuộc nghiên cứu này, vì nó là thống kê năng lượng không huấn luyện, không phải bộ phát hiện dựa trên tái tạo. Kết quả q1350 của nó vẫn giữ nguyên trong lượt đó.
- Huấn luyện (sửa trước khi chạy): runner q1350 lưu trọng số nhưng không có hàm nạp lại, nên mọi mô hình được huấn luyện lại với seed và cấu hình của q1350, qua cùng mã huấn luyện. Mỗi mô hình fit một lần cho mỗi seed. Mask chỉ áp dụng lúc chấm test, nên không mô hình nào được fit lại theo mask. AUC với đầu vào đầy đủ được so với q1350 để kiểm tra khả năng tái lập.
- Các nhóm được cố định trong [sensor_groups_q1360.json](../configs/experiments/sensor_groups_q1360.json), chỉ dựa trên dữ liệu healthy fit hoặc sơ đồ lắp đặt:
  - HellBridge: 10 mặt cắt mặt cầu S1–S10, mỗi mặt cắt 4 sensor. Gom cụm theo tương quan healthy với K=10 cho ra đúng 10 mặt cắt này.
  - QUGS: 6 cụm tương quan healthy C1–C6 (nhóm chính). Thêm 6 khối chỉ số liên tiếp B1–B6, mỗi khối 5 kênh, làm cách chia đối chứng không phụ thuộc bố trí.
- Chấm điểm trên các kênh còn đo như q1350. Chính sách chính là two_tail chỉ hiệu chỉnh từ healthy; báo thêm ngưỡng same_mask và clean_frozen.

### Điều kiện
1. Đầu vào đầy đủ.
2. Bỏ trọn một nhóm: mọi nhóm của mọi cách chia (HellBridge 10, QUGS 6 + 6).
3. Mất cả vùng: bỏ cặp nhóm (HellBridge 9 cặp mặt cắt kề nhau; QUGS cả 15 cặp cụm).
4. Đối chứng ngẫu nhiên cùng số sensor: 20 mask cho mỗi số lượng sensor bị bỏ xuất hiện ở điều kiện 2 và 3. Mỗi hoán vị ngẫu nhiên mới của các kênh được cắt thành các khối liên tiếp có kích thước đó, phần kênh thừa bị bỏ, nên các kênh bị bỏ với số lần gần như bằng nhau. Bỏ qua mask trùng với một nhóm, một cặp hoặc một mask đối chứng trước đó. Các mask dùng chung cho mọi seed.

### Chỉ tiêu
Với mô hình m, seed s và nhóm g, mức giảm là Δ = AUC(đầy đủ) − AUC(bỏ nhóm). Mức giảm đối chứng Δ_rand(n) là trung bình trên 20 mask ngẫu nhiên có cùng số sensor n.

- **E1, mức giảm vượt đối chứng:** E_g = Δ_g − Δ_rand(n_g), tính theo từng seed. Báo trung bình và SD mẫu qua seed, kiểm định đổi dấu chính xác qua 10 seed, và q Benjamini–Hochberg trong từng mô hình × dataset × cách chia. Một nhóm chỉ được coi là "quan trọng" nếu q < 0,05 và E_g > 0 ở ít nhất 8/10 seed.
- **E2, nhóm ảnh hưởng nhất:** nhóm có E_g trung bình lớn nhất, kèm xác suất bootstrap qua seed (1.000 lần lấy mẫu lại).
- **E3, mức giữ lại ở nhóm tệ nhất:** R_worst = min_g (AUC_g − 0,5)/(AUC_đầy đủ − 0,5). Báo chênh lệch ghép cặp CLMM Local Scan − TimesNet qua seed.
- **E4, mất cả vùng:** E cho cặp nhóm. Báo thêm tương tác E_cặp − (E_g1 + E_g2); dương nghĩa là mất trọn một vùng thiệt hơn tổng hai phần.
- **E5, mức nhất quán:** tương quan Spearman của E_g giữa các mô hình, và kiểm tra các kỳ vọng đã ghi trong config (nhóm lớn nhất của TimesNet là C5/C6 trên QUGS và S8/S3/S2 trên HellBridge; CLMM Local Scan không có nhóm nào với q < 0,05).
- **Phụ:** recall và FPR tại ngưỡng healthy, recall tại FPR ≤ 5%, AUC theo từng trạng thái hư hỏng.

### Chẩn đoán AUC tăng khi mất sensor
Trong q1350, AUC của CLMM Local Scan tăng khi mất ít sensor. Với mỗi mask, báo trung vị thay đổi của điểm two_tail so với đầu vào đầy đủ, tách riêng cửa sổ test healthy và cửa sổ test hư hỏng. Phép đo này cho biết AUC tăng là do điểm healthy giảm hay điểm hư hỏng tăng. Đây chỉ là kiểm tra mô tả, không thay đổi cách chấm điểm.

### Quy tắc
- Nhãn test chỉ dùng để tính metric. Không đổi nhóm, mask, ngưỡng, chỉ tiêu hay quy tắc kết luận sau khi đã xem kết quả.
- Kết quả trái với kỳ vọng, hoặc CLMM Local Scan có nhóm giảm vượt đối chứng có ý nghĩa, được ghi vào NEGATIVE_RESULTS.md (EN+VI).
- Thí nghiệm chạy trên Kaggle; chạy local chỉ để smoke test.
- Đầu ra: mask kèm nhãn nhóm, metric theo seed cho mọi mask và chính sách, bảng chỉ tiêu E1–E5, điểm từng cửa sổ, chẩn đoán dịch chuyển điểm, và hình heatmap và biểu đồ cột (mô hình × nhóm).


## Amendment 3 / Bổ sung 3 (before the run / trước khi chạy)

- **Progressive nested removal.** Whole groups are removed one after another up to 50% of channels in pre-fixed orders: `span_forward` (index order), `redundant_first` (ascending healthy-fit conditional variance, shrinkage 0.05, healthy fit windows only) and 20 random group permutations (HellBridge sections; Qatar blocks B1-B6). Absolute AUC, recall at FPR<=5% and FPR are reported in `absolute_metrics_by_mask_family.csv` (also for random controls). No order is chosen from test results.
- **Relative Energy** is kept in the model list.
- Models are retrained with the q1350 seeds on Kaggle. Loading q1350 weights remains optional (`saved_weights.py`) and is not used for the reported run until the complete-input AUC reproduces `complete.csv`.
- Scenario wording: sensor loss is a simulated stress scenario added by the authors, not a failure in the datasets.

- **Loại bỏ lũy tiến lồng nhau.** Bỏ nguyên nhóm lần lượt tới 50% kênh theo thứ tự định trước: `span_forward`, `redundant_first` (phương sai có điều kiện tăng dần, chỉ dữ liệu khoẻ) và 20 hoán vị ngẫu nhiên. AUC tuyệt đối, recall tại FPR<=5% và FPR (cả nhóm ngẫu nhiên) nằm trong `absolute_metrics_by_mask_family.csv`. Không chọn thứ tự theo kết quả test.
- Giữ Relative Energy. Mô hình huấn luyện lại theo seed q1350 trên Kaggle; nạp trọng số q1350 chỉ là tuỳ chọn, chưa dùng cho kết quả báo cáo.
- Mất cảm biến là kịch bản căng thẳng mô phỏng do tác giả thêm vào, không phải lỗi của bộ dữ liệu.

## Amendment 4 / Bổ sung 4

Local Scan's gain centre is fitted per distinct group mask from healthy reference windows only (the q1350 head stored centres only for 10/30/50% loss counts; group masks have other sizes). / Tâm gain của Local Scan được ước lượng riêng cho từng mặt nạ nhóm, chỉ từ cửa sổ khoẻ (q1350 chỉ lưu tâm cho số kênh mất 10/30/50%).
