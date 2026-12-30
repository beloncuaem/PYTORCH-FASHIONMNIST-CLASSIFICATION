"""S5 Tuning — M05 (TV5, Phase 3): chạy 3 config trong src/config.py."""


def main():
    """Chạy EXPERIMENTS (mỗi config 10 epochs, batch 64).

    Ghi results/experiments.json; vẽ figures/loss_comparison.png và
    figures/predictions.png (lưới 4x8, viền xanh = đúng, đỏ = sai).
    Chọn config accuracy cao nhất; hòa thì giữ baseline-adam.
    """
    raise NotImplementedError("M05 (S5 Tuning): implement run_experiments.main")


if __name__ == "__main__":
    main()
