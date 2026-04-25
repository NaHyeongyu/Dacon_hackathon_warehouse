from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import N_SPLITS, RANDOM_STATE, TARGET, TRAIN_PATH  # noqa: E402
from src.metrics import mae_constant, mean, median  # noqa: E402
from src.splits import group_kfold_indices, random_kfold_indices  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
SUMMARY_CSV = REPORT_DIR / "validation_baseline_summary.csv"
SUMMARY_JSON = REPORT_DIR / "validation_baseline_summary.json"
SUMMARY_MD = REPORT_DIR / "validation_baseline_summary.md"


@dataclass(frozen=True)
class TrainData:
    targets: list[float]
    scenario_ids: list[str]
    layout_ids: list[str]


@dataclass(frozen=True)
class FoldResult:
    split: str
    fold: int
    train_rows: int
    valid_rows: int
    train_scenarios: int
    valid_scenarios: int
    scenario_overlap: int
    train_layouts: int
    valid_layouts: int
    layout_overlap: int
    train_target_median: float
    valid_target_median: float
    valid_target_mean: float
    valid_mae: float


def load_train_data(path: Path) -> TrainData:
    targets: list[float] = []
    scenario_ids: list[str] = []
    layout_ids: list[str] = []

    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required = {"scenario_id", "layout_id", TARGET}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required train columns: {sorted(missing)}")

        for row in reader:
            targets.append(float(row[TARGET]))
            scenario_ids.append(row["scenario_id"])
            layout_ids.append(row["layout_id"])

    return TrainData(targets=targets, scenario_ids=scenario_ids, layout_ids=layout_ids)


def complement_indices(n_rows: int, validation_indices: list[int]) -> list[int]:
    validation_set = set(validation_indices)
    return [index for index in range(n_rows) if index not in validation_set]


def evaluate_split(data: TrainData, split_name: str, folds: list[list[int]]) -> list[FoldResult]:
    n_rows = len(data.targets)
    results: list[FoldResult] = []

    for fold_idx, valid_indices in enumerate(folds, start=1):
        train_indices = complement_indices(n_rows, valid_indices)

        train_targets = [data.targets[index] for index in train_indices]
        valid_targets = [data.targets[index] for index in valid_indices]
        prediction = median(train_targets)

        train_scenarios = {data.scenario_ids[index] for index in train_indices}
        valid_scenarios = {data.scenario_ids[index] for index in valid_indices}
        train_layouts = {data.layout_ids[index] for index in train_indices}
        valid_layouts = {data.layout_ids[index] for index in valid_indices}

        results.append(
            FoldResult(
                split=split_name,
                fold=fold_idx,
                train_rows=len(train_indices),
                valid_rows=len(valid_indices),
                train_scenarios=len(train_scenarios),
                valid_scenarios=len(valid_scenarios),
                scenario_overlap=len(train_scenarios & valid_scenarios),
                train_layouts=len(train_layouts),
                valid_layouts=len(valid_layouts),
                layout_overlap=len(train_layouts & valid_layouts),
                train_target_median=prediction,
                valid_target_median=median(valid_targets),
                valid_target_mean=mean(valid_targets),
                valid_mae=mae_constant(valid_targets, prediction),
            )
        )

    return results


def summarize(results: list[FoldResult]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}

    for split in sorted({result.split for result in results}):
        split_results = [result for result in results if result.split == split]
        total_valid_rows = sum(result.valid_rows for result in split_results)
        weighted_mae = (
            sum(result.valid_mae * result.valid_rows for result in split_results) / total_valid_rows
        )
        summary[split] = {
            "folds": len(split_results),
            "valid_rows": total_valid_rows,
            "weighted_mae": weighted_mae,
            "mean_fold_mae": mean([result.valid_mae for result in split_results]),
            "min_fold_mae": min(result.valid_mae for result in split_results),
            "max_fold_mae": max(result.valid_mae for result in split_results),
            "mean_scenario_overlap": mean([result.scenario_overlap for result in split_results]),
            "mean_layout_overlap": mean([result.layout_overlap for result in split_results]),
        }

    return summary


def write_csv(results: list[FoldResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(result) for result in results]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(results: list[FoldResult], path: Path) -> None:
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_path": str(TRAIN_PATH.relative_to(PROJECT_ROOT)),
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "summary": summarize(results),
        "folds": [asdict(result) for result in results],
    }
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")


def write_markdown(results: list[FoldResult], path: Path) -> None:
    summary = summarize(results)
    lines = [
        "# Validation Baseline Summary",
        "",
        f"- created_at_utc: `{datetime.now(timezone.utc).isoformat()}`",
        f"- target: `{TARGET}`",
        f"- n_splits: `{N_SPLITS}`",
        f"- random_state: `{RANDOM_STATE}`",
        "- model: fold train target median constant predictor",
        "",
        "## Split Summary",
        "",
        "| split | weighted_mae | min_fold_mae | max_fold_mae | mean_scenario_overlap | mean_layout_overlap |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for split, values in summary.items():
        lines.append(
            "| "
            f"{split} | "
            f"{values['weighted_mae']:.6f} | "
            f"{values['min_fold_mae']:.6f} | "
            f"{values['max_fold_mae']:.6f} | "
            f"{values['mean_scenario_overlap']:.2f} | "
            f"{values['mean_layout_overlap']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Fold Details",
            "",
            "| split | fold | valid_rows | valid_scenarios | scenario_overlap | valid_layouts | layout_overlap | train_median | valid_median | valid_mae |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for result in results:
        lines.append(
            "| "
            f"{result.split} | "
            f"{result.fold} | "
            f"{result.valid_rows} | "
            f"{result.valid_scenarios} | "
            f"{result.scenario_overlap} | "
            f"{result.valid_layouts} | "
            f"{result.layout_overlap} | "
            f"{result.train_target_median:.6f} | "
            f"{result.valid_target_median:.6f} | "
            f"{result.valid_mae:.6f} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    data = load_train_data(TRAIN_PATH)
    n_rows = len(data.targets)

    split_folds = {
        "random_kfold": random_kfold_indices(n_rows, N_SPLITS, RANDOM_STATE),
        "scenario_group_kfold": group_kfold_indices(data.scenario_ids, N_SPLITS, RANDOM_STATE),
        "layout_group_holdout": group_kfold_indices(data.layout_ids, N_SPLITS, RANDOM_STATE),
    }

    results: list[FoldResult] = []
    for split_name, folds in split_folds.items():
        results.extend(evaluate_split(data, split_name, folds))

    write_csv(results, SUMMARY_CSV)
    write_json(results, SUMMARY_JSON)
    write_markdown(results, SUMMARY_MD)

    print(f"Wrote {SUMMARY_CSV.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}")
    print()
    print("Split summary")
    for split, values in summarize(results).items():
        print(
            f"- {split}: weighted_mae={values['weighted_mae']:.6f}, "
            f"scenario_overlap={values['mean_scenario_overlap']:.2f}, "
            f"layout_overlap={values['mean_layout_overlap']:.2f}"
        )


if __name__ == "__main__":
    main()
