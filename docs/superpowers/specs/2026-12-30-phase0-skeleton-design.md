# Phase 0 Skeleton — Design (đã duyệt 2026-12-30)

**Nguồn:** Kế hoạch nhóm (Google Sheet, gid=0) — Practice 1: PyTorch FashionMNIST Classification, 6 thành viên / 6 stage.
**Người làm Phase 0:** TV6 (Bùi Ngô Anh Quang, lead tích hợp).

## Intent

Tạo khung repo để 6 thành viên làm việc song song trên 6 branch/PR riêng mà không giẫm interface của nhau.

## Goals (Phase 0)

- Cấu trúc thư mục + stub đúng interface đã chốt (xem DESIGN.md), chưa implement thuật toán.
- `src/config.py`: seed 42, batch 64, root `data`, 3 config tuning đúng sheet.
- `.gitignore`, `requirements.txt`, `DEFINE.md`, `DESIGN.md`, khung `ai_usage.md` (7 mục), README khung 10 mục.
- `.github/CODEOWNERS` dạng placeholder `@beloncuaem` + TODO username từng module (sheet chưa có GitHub username của TV1–TV5).
- 6 GitHub issue, mỗi issue = 1 stage kèm deliverable + gate + quy ước branch/commit.

## Non-goals

- Không implement M01–M06, không train model, không tạo `test_pipeline.py` chính thức.
- Không mời collaborator (chưa có username), không tạo label/milestone ngoài 6 issue.

## Approaches đã xét

1. **Phase 0 skeleton (đã chọn):** rẻ, đúng phân công, interface khóa trước.
2. Phase 0 + MVP 2 epoch: lấn việc TV1–TV4, dễ xung đột PR. Loại.
3. Làm full S1–S6: phá cơ chế PR/CODEOWNERS từng người. Loại.

## Quyết định khóa (builder được tự sửa trong giới hạn này)

- Mọi hàm nghiệp vụ trong stub `raise NotImplementedError` kèm tên module/stage;
  docstring ghi đúng signature, shape và gate của stage đó.
- Test Phase 0 (`tests/test_skeleton.py`) không import torch: kiểm `src/config.py` trực tiếp
  và interface của các module khác qua AST, để chạy được trên máy chưa cài torch.
- Làm việc trên branch `feature/m06-report-beloncuaem`, mở PR vào `main`, tự merge (Phase 0 là việc của lead/repo owner).

## Rủi ro còn mở

- CODEOWNERS chưa đúng người cho tới khi có username 6 thành viên.
- Interface stub có thể phải chỉnh nhỏ khi TV1–TV4 implement thật; chỉnh phải sửa cả DESIGN.md trong cùng PR.
