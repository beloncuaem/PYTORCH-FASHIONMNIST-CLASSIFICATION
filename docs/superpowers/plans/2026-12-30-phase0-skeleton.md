# Phase 0 Skeleton Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dựng khung repo Phase 0 (TV6/M06) để 6 thành viên bắt đầu 6 stage độc lập.

**Architecture:** Thư mục `src/{data,model,training,evaluation,experiments}` chứa stub khóa interface; `src/config.py` là nguồn hằng số chung duy nhất. Docs (`DEFINE/DESIGN/ai_usage/README`) đóng khung quy trình Vibecoding; GitHub issues là bản phân công thi hành.

**Tech Stack:** Python, PyTorch/torchvision (mã thật ở các phase sau), pytest, GitHub CLI.

**Spec:** `docs/superpowers/specs/2026-12-30-phase0-skeleton-design.md`

## Global Constraints

- Dataset: FashionMNIST, root `data`, `Compose([ToTensor(), Normalize((0.5,), (0.5,))])`, train 60.000 / test 10.000, batch 64, seed 42.
- FashionMLP mặc định: 784 → 256 → 10 logits (không Softmax cuối), đúng 203.530 tham số.
- Gate cuối: test accuracy ≥ 85% sau 10 epochs; không commit `data/`.
- Branch: `feature/m0X-<role>-<username>`; commit: `feat(m0X): ...` / `docs(m06): ...`.
- CODEOWNERS ở Phase 0 là placeholder `@beloncuaem` kèm TODO username thật.

## Review Focus

- Thiếu torch trên máy test: test skeleton phải chạy không cần torch (config + AST).
- Nhầm thứ tự 10 class FashionMNIST: khóa `CLASS_NAMES` một lần ở `src/data/dataset.py`.
- Lệch tên hàm giữa các stage: signature khóa trong DESIGN.md, test AST kiểm đúng tên.
- Commit nhầm dữ liệu/model: `.gitignore` chặn `data/`, `models/*.pt`, ảnh/json sinh ra.
- CODEOWNERS placeholder bị hiểu là phân quyền thật: ghi TODO rõ trong file.

---

### Task 1: Config + nền repo

**Files:**
- Create: `.gitignore`, `requirements.txt`, `src/config.py`, `src/__init__.py`, `src/{data,model,training,evaluation,experiments}/__init__.py`
- Create: `figures/.gitkeep`, `results/.gitkeep`, `models/.gitkeep`, `tests/__init__.py`

**Interfaces:**
- Produces: `SEED=42`, `BATCH_SIZE=64`, `DATA_ROOT="data"`, `EPOCHS=10`, `CLASS_NAMES` nằm ở data module, `EXPERIMENTS` = 3 dict `{name, optimizer, lr, hidden}` đúng sheet.

- [ ] Tạo các file trên với hằng số đúng Global Constraints.
- [ ] Verify: `python -c "from src.config import EXPERIMENTS; print(len(EXPERIMENTS))"` → `3`.

### Task 2: Stub M01–M05 + pipeline

**Files:**
- Create: `src/data/dataset.py`, `src/model/network.py`, `src/training/trainer.py`, `src/evaluation/metrics.py`, `src/experiments/run_experiments.py`, `run_pipeline.py`

**Interfaces:**
- Consumes: hằng số từ Task 1.
- Produces: `get_dataloaders`, `CLASS_NAMES`; `FashionMLP`, `autograd_demo`; `train_one_epoch`, `train_model`, `save_checkpoint`, `load_checkpoint`; `evaluate_model`, `per_class_accuracy`, `confusion_matrix`, `predict_samples`; `main` (experiments + pipeline, pipeline có `--epochs`).

- [ ] Viết stub `raise NotImplementedError` + docstring gồm signature/shape/gate của stage.
- [ ] Verify: `python -m compileall src run_pipeline.py` → không lỗi.

### Task 3: Tài liệu + CODEOWNERS

**Files:**
- Create: `DEFINE.md`, `DESIGN.md`, `ai_usage.md`, `.github/CODEOWNERS`
- Modify: `README.md` (khung 10 mục)

**Interfaces:**
- Produces: bảng module/signature/gate dùng chung; 7 mục khung ai_usage; CODEOWNERS placeholder.

- [ ] Viết theo spec; README giữ nguyên tiêu đề gốc ở đầu file.
- [ ] Verify: `grep -c "^## " README.md` → `10`.

### Task 4: Test skeleton

**Files:**
- Create: `tests/test_skeleton.py`

**Interfaces:**
- Consumes: `EXPERIMENTS`, `CLASS_NAMES`, AST của 5 module stub.
- Produces: 3 test pass không cần torch.

- [ ] Viết test: config đúng 3 experiments; `CLASS_NAMES` đủ 10, đúng thứ tự; AST thấy đủ tên hàm khóa.
- [ ] Run: `python -m pytest tests/test_skeleton.py -q` → PASS.

### Task 5: GitHub — branch, PR, 6 issue

**Files:** không thêm file code.

- [ ] Tạo branch `feature/m06-report-beloncuaem`, commit `chore(m06): Phase 0 skeleton...`, push.
- [ ] Mở PR vào `main`, merge.
- [ ] Tạo 6 issue (S1–S6) bằng `gh issue create`, thân issue gồm nhiệm vụ/deliverable/gate/branch.
- [ ] Verify: `gh issue list` thấy 6 issue OPEN; `git log --oneline -3` trên `main` có commit Phase 0.
