from __future__ import annotations

import csv
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    ID_COLS,
    LAYOUT_KEY,
    LAYOUT_PATH,
    SAMPLE_SUBMISSION_PATH,
    TARGET,
    TEST_PATH,
    TRAIN_PATH,
)


def read_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return next(csv.reader(file))


def count_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as file:
        return sum(1 for _ in file) - 1


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")


def main() -> None:
    paths = {
        "train": TRAIN_PATH,
        "test": TEST_PATH,
        "layout": LAYOUT_PATH,
        "sample_submission": SAMPLE_SUBMISSION_PATH,
    }

    print("Data files")
    for name, path in paths.items():
        require_file(path)
        print(f"- {name}: {path}")

    train_cols = read_header(TRAIN_PATH)
    test_cols = read_header(TEST_PATH)
    layout_cols = read_header(LAYOUT_PATH)
    sample_cols = read_header(SAMPLE_SUBMISSION_PATH)

    missing_id_cols = [col for col in ID_COLS if col not in train_cols]
    if missing_id_cols:
        raise ValueError(f"Missing ID columns in train: {missing_id_cols}")

    if TARGET not in train_cols:
        raise ValueError(f"Target column missing in train: {TARGET}")
    if TARGET in test_cols:
        raise ValueError(f"Target column should not exist in test: {TARGET}")
    if LAYOUT_KEY not in layout_cols:
        raise ValueError(f"Layout key missing in layout file: {LAYOUT_KEY}")
    if sample_cols != ["ID", TARGET]:
        raise ValueError(f"Unexpected sample submission columns: {sample_cols}")

    train_features = [col for col in train_cols if col not in [*ID_COLS, TARGET]]
    test_features = [col for col in test_cols if col not in ID_COLS]

    if train_features != test_features:
        missing_in_test = sorted(set(train_features) - set(test_features))
        extra_in_test = sorted(set(test_features) - set(train_features))
        raise ValueError(
            "Train/test feature mismatch. "
            f"missing_in_test={missing_in_test}, extra_in_test={extra_in_test}"
        )

    print("\nSchema")
    print(f"- train columns: {len(train_cols)}")
    print(f"- test columns: {len(test_cols)}")
    print(f"- operation features: {len(train_features)}")
    print(f"- layout columns: {len(layout_cols)}")

    print("\nRow counts")
    for name, path in paths.items():
        print(f"- {name}: {count_rows(path):,}")

    print("\nOK")


if __name__ == "__main__":
    main()
