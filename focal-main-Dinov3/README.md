FOCAL + DINOv3

Các thay đổi chính

1. Thêm backbone DINOv3
Tạo file `src/models/DINOv3.py`.
Load model pretrained:`facebook/dinov3-vits16-pretrain-lvd1689m`
Dùng `AutoModel.from_pretrained(...)`.
Chuyển spectrogram sang 3 kênh, resize về kích thước input của DINOv3.
Lấy feature CLS của DINOv3 và chiếu về `emb_dim = 256` để tương thích với FOCAL.
Giữ nguyên interface của backbone cũ:`forward(freq_x, class_head=True, proj_head=False)`.

2. Cập nhật `model_selection.py`
Import `DINOv3`.
Thêm nhánh:
     ```python
     elif args.model == "DINOv3":
         classifier = DINOv3(args)
     ```

3. Cập nhật `MOD.yaml`
Thêm block cấu hình `DINOv3`.
Thêm:
     ```yaml
     temperature:
         DINOv3: 0.07
     ```
Thêm weight decay cho DINOv3 ở phần fine-tune.
Có tùy chọn:
     ```yaml
     freeze_backbone: True/False
     ```

4. Điều chỉnh freeze backbone
Trong `weight_utils.py`, không dùng cơ chế `freeze_patch_embedding` của Swin cho DINOv3.
Việc freeze DINOv3 được điều khiển bằng `freeze_backbone` trong `MOD.yaml`.

5. Cập nhật hàm FOCAL loss cho DINOv3
Tệp `src/models/loss.py` bổ sung nhánh xử lý riêng cho DINOv3.
5.1. Kiểm tra đầu vào. 
Loss nhận embedding dạng `[số mẫu, số chiều]` hoặc `[số chuỗi, độ dài chuỗi, số chiều]`. Các embedding phải có đủ mẫu để tạo thành từng chuỗi và có số chiều chẵn để chia thành đặc trưng chung (`shared`) và đặc trưng riêng (`private`). Đầu vào FP16 và BF16 được chuyển sang FP32 trước khi tính loss.
5.2. Sửa thành phần trực giao. 
Với DINOv3, thành phần này dùng `mean(cosine_similarity²)`. Hai vector song song hoặc ngược hướng đều bị phạt. Hai vector vuông góc có mức phạt bằng 0. Thay đổi áp dụng cho cặp `shared–private` trong cùng loại tín hiệu và cặp `private–private` giữa các loại tín hiệu.
5.3. Xử lý batch có ít chuỗi.
Thành phần xếp hạng theo thời gian được bỏ qua khi batch chỉ có một chuỗi hoặc mỗi chuỗi chỉ có một mẫu, vì thiếu cặp hợp lệ để so sánh. Loss tổng vẫn gồm bốn thành phần của FOCAL.
