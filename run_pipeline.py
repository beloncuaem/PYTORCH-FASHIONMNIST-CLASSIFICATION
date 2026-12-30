"""S6 Packaging — M06 (TV6, Phase 4): chạy toàn pipeline S1 -> S6.

Dừng ngay khi một gate fail; hỗ trợ --epochs để chạy nhanh (MVP/smoke).
"""

import argparse

from src.config import EPOCHS


def main():
    parser = argparse.ArgumentParser(description="FashionMNIST classification pipeline")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Số epochs train")
    args = parser.parse_args()
    raise NotImplementedError(
        f"M06 (S6 Packaging, Phase 4): implement pipeline (epochs={args.epochs})"
    )


if __name__ == "__main__":
    main()
