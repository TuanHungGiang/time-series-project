# Single-channel loss with the matched baseline suite

## English

Use the single-sensor protocol with the original QUGS A and HellBridge splits, detrending, healthy-only partitions, batch 48 and ten seeds. Train the five neural backbones with a 50-epoch budget and patience 10. CLMM Local Scan shares the TimesNet backbone and uses the fitted CLMM score internally. The plain CLMM score is not reported as a method in this comparison. Run PCA-SPE and Relative Energy once per dataset. Model sources are pinned to the original matched commits.

Compare complete input and each same-channel removal across methods. Keep native scores with both same-mask and frozen clean thresholds. As in the prior QUGS audit, report a separate, uniformly applied two-tail score derived from healthy calibration, with no label-driven polarity changes. Use window-level metrics. Paired comparisons align the same seed for stochastic models and compare each CLMM seed with the fixed deterministic estimate for PCA and Relative Energy. Standard deviations describe variation across training seeds. The ZIP saves per-window scores, sensor and damage-state tables, loss and epoch logs, TimesNet/adapter weights and plots. Dataset runs can be split across sessions.

## Tiếng Việt

Dùng giao thức bỏ từng kênh với split QUGS A và HellBridge gốc, khử xu thế, các tập healthy, batch 48 và 10 seed. Huấn luyện năm backbone học sâu với tối đa 50 epoch và patience 10. CLMM Local Scan dùng chung backbone với TimesNet và dùng điểm CLMM trong phép tính đầu ra. Bảng so sánh chỉ báo cáo Local Scan làm phương pháp đề xuất. PCA-SPE và Relative Energy chạy một lần trên mỗi bộ dữ liệu. Khóa mã nguồn baseline theo commit của lượt đã đối chiếu.

So sánh clean và từng kênh bị bỏ trên cùng dữ liệu giữa các phương pháp. Giữ điểm gốc với ngưỡng cùng mask và ngưỡng clean cố định. Tương tự audit QUGS trước đó, báo riêng điểm hai đuôi tính từ healthy calibration theo cùng quy tắc cho mọi phương pháp. Tính metrics theo cửa sổ. Ghép cùng seed giữa các mô hình ngẫu nhiên. Với PCA và Relative Energy, so từng seed CLMM với cùng kết quả xác định. SD phản ánh độ biến động qua seed huấn luyện. ZIP lưu điểm từng cửa sổ, bảng theo cảm biến và trạng thái, loss, epoch, trọng số TimesNet/adapter và hình. Có thể tách hai bộ dữ liệu ra hai session.
