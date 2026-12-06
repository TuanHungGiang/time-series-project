# QUGS and HellBridge ten-seed paper run

## English

Run [the single Kaggle cell](../experiments/kaggle_qugs_hellbridge_10seed.py) with GPU, Internet, QUGS Dataset A and HellBridge. The launcher pins the runner and baseline source commits and saves both under `run_environment.json`.

This run repeats the three-seed audit's batch-48 benchmark with ten seeds, the same within-A QUGS split and P2_NM_Z HellBridge split, 1,024 points, at most 50 epochs and patience of 10 on healthy reference loss. The same five masks per loss level are shared by all methods at 10%, 30% and 50%. Native metrics are primary. The separate two-sided score audit reuses native scores. PCA-SPE and relative energy use one deterministic fit per dataset. Average the five masks within each seed, then report mean ± sample SD across seeds. Healthy time blocks within each dataset share recordings with development, so this comparison supports within-recording evaluation.

The ZIP contains the window manifest, exact masks, signal traces, Welch PSD, loss curves and checkpoint epochs, native ROC/PR points, test and calibration scores by window, state-specific results, threshold-policy results and paired changes relative to complete input and TimesNet. PNG and vector PDF figures cover signal traces, spectra, retained energy, detection, score distributions, losses and ranking reversals. Deterministic methods have one seed match in the TimesNet contrast table. The runner reuses finished jobs in the same Kaggle working directory.

## Tiếng Việt

Chạy [một cell Kaggle](../experiments/kaggle_qugs_hellbridge_10seed.py) khi đã bật GPU, Internet và gắn QUGS Dataset A cùng HellBridge. Mã lưu hai commit dùng cho runner và baseline tại `run_environment.json`.

Lượt này mở rộng cấu hình batch 48 của audit 3 seed lên 10 seed. Giữ split nội bộ QUGS A, split HellBridge P2_NM_Z, cửa sổ 1.024 điểm, tối đa 50 epoch và patience 10 theo loss tham chiếu healthy. Mọi phương pháp dùng cùng 5 mask tại mỗi mức mất 10%, 30% và 50%. Kết quả chính dùng điểm gốc. Audit hai đuôi dùng lại điểm đã lưu. PCA-SPE và năng lượng tương đối fit xác định một lần trên mỗi bộ dữ liệu. Tính trung bình qua 5 mask trong từng seed rồi báo cáo mean ± SD mẫu qua các seed. Các cửa sổ healthy test lấy từ cùng bản ghi với phần phát triển nên phạm vi là đánh giá trong cùng bản ghi.

ZIP lưu manifest, mask, tín hiệu, phổ Welch, loss, epoch tốt nhất, điểm test và calibration theo cửa sổ, các điểm ROC/PR, kết quả theo trạng thái, hai chính sách ngưỡng và chênh lệch ghép cặp so với clean và TimesNet. Các hình PNG và PDF vector biểu diễn tín hiệu, phổ, năng lượng, khả năng phát hiện, phân phối điểm, loss và đảo hạng. Phương pháp xác định chỉ có một seed chung trong bảng đối chiếu TimesNet. Lượt chạy lại trong cùng thư mục Kaggle sẽ dùng lại các job đã xong.
