# ai_usage.md — Khai báo sử dụng AI

> Mỗi thành viên tự điền và chịu trách nhiệm phần của mình.
> Phần nào do AI sinh ra phải được người phụ trách hiểu, kiểm chứng và sửa được —
> không dán code AI mà không giải thích được trong PR/trình bày.

## 1. Nguyên tắc

Tuân thủ Vibecoding Rule: Define → Design → Break down → Build MVP → Implement →
Test → Refactor → Commit → Document. AI chỉ hỗ trợ, thành viên giữ quyền quyết định cuối.

## 2. Bảng khai báo theo thành viên

| Thành viên | Module | Phần dùng AI | Phần tự làm/kiểm chứng | PR |
|---|---|---|---|---|
| Quý Phan | M01 (Data) | _đang điền_ | Log notebook thật: train 60.000/test 10.000, batch `(64,1,28,28)`, pixel [-1, 1]; `figures/sample_grid.png` | _đang điền_ |
| Tài | M02 (Model) | M02 (Model) | Claude viết bản nháp `src/model/network.py`, chạy kiểm tra và soạn mô tả PR |Đã chạy lại trên Google Colab: output (4, 10), 203.530 tham số, gradient đúng 2*x | _link PR_ |
| Thái Trí | M03 (Training) | ChatGPT (Codex) hỗ trợ viết vòng huấn luyện, lưu/nạp, biểu đồ và kiểm thử. | Đã kiểm thử tự động 2 epoch trên CPU. Thái Trí cần chạy lại với M04 và xác nhận kết quả trước khi chốt. | _link PR_ |
| TV4 | M04 (Evaluation) | _đang điền_ | _đang điền_ | _link PR_ |
| TV5 | M05 (Tuning) | _đang điền_ | _đang điền_ | _link PR_ |
| Bùi Ngô Anh Quang | M06 (Packaging/Report) | Phase 0 skeleton (repo setup) | Kiểm tra chạy thật toàn bộ pipeline ở Phase 4 | _link PR_ |

## 3. Quy trình làm việc với AI

1. Tự viết Define/Design và interface trước khi nhờ AI sinh code.
2. Chạy thử (Build MVP) output của AI, đối chiếu các gate trong DESIGN.md.
3. Sửa/refactor bằng tay những phần chưa đúng; ghi rõ trong mô tả PR.

## 4. Công cụ AI được dùng

_Đang điền theo từng thành viên (tên công cụ + mục đích sử dụng)._

- M03 · ChatGPT (Codex) đối chiếu issue #4 với DESIGN.md, viết mã và chạy pytest. Yêu cầu ban đầu là làm phần Thái Trí sao cho phù hợp với mã nguồn trên GitHub.

## 5. Kiểm chứng thủ công

- Chạy lại toàn bộ code AI đề xuất trên máy của mình, dán log thật vào PR.
- Đối chiếu shape/tham số/accuracy với gate của module (xem DESIGN.md).

## 6. Liêm chính học thuật

- Không dùng AI để thay thế phần bắt buộc tự trình bày/giải thích khi được hỏi.
- Trích dẫn rõ nguồn khi AI gợi ý ý tưởng/code tham khảo từ bên ngoài repo.

## 7. Nhật ký sử dụng

_Đang điền: ngày, thành viên, việc đã nhờ AI, kết quả sau kiểm chứng._

### 02/01/2027 · Thái Trí · M03

- Giữ nguyên bốn chữ ký hàm của M03. Dùng chung vòng lặp nội bộ để lấy accuracy mà vẫn trả đúng một giá trị loss từ `train_one_epoch`.
- Tính loss theo số mẫu thực tế trong từng batch. Nạp `state_dict` vào một FashionMLP mới và kiểm tra mọi logit trên 10.000 ảnh test.
- Phiên chạy do AI hỗ trợ trên bản `b439792` dùng seed 42 và Adam với lr 0.001. Train loss giảm từ 0.485992 xuống 0.372425. Không có nhãn dự đoán nào thay đổi sau khi nạp lại.
- M04 ở phiên bản này còn trống. Số đo test do hàm tạm của M03 tính với `eval()` và `no_grad()`. Khi M04 đã hoàn thiện, chạy lại `python -m src.training.mvp` và đối chiếu log. Chưa ghi nhận chỉnh sửa hoặc xác nhận thủ công từ thành viên.
