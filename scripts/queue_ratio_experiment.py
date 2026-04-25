from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LAYOUT_PATH, N_SPLITS, RANDOM_STATE, TARGET, TRAIN_PATH  # noqa: E402
from src.features import (  # noqa: E402
    build_operation_with_layout,
    build_operation_with_layout_queue,
    operation_feature_columns,
)
from src.modeling import LGBM_BASELINE_PARAMS, mae, package_versions  # noqa: E402
from src.splits import group_kfold_indices, random_kfold_indices  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
SUMMARY_CSV = REPORT_DIR / "queue_ratio_summary.csv"
SUMMARY_JSON = REPORT_DIR / "queue_ratio_summary.json"
SUMMARY_MD = REPORT_DIR / "queue_ratio_summary.md"


@dataclass(frozen=True)
class FoldResult:
    experiment: str
    feature_set: str
    split: str
    fold: int
    train_rows: int
    valid_rows: int
    scenario_overlap: int
    layout_overlap: int
    feature_count: int
    best_iteration: int
    valid_mae: float


def build_splits(train: pd.DataFrame) -> dict[str, list[list[int]]]:
    n_rows = len(train)
    scenario_ids = train["scenario_id"].astype(str).tolist()
    layout_ids = train["layout_id"].astype(str).tolist()
    return {
        "random_kfold": random_kfold_indices(n_rows, N_SPLITS, RANDOM_STATE),
        "scenario_group_kfold": group_kfold_indices(scenario_ids, N_SPLITS, RANDOM_STATE),
        "layout_group_holdout": group_kfold_indices(layout_ids, N_SPLITS, RANDOM_STATE),
    }


def evaluate_feature_set(
    train: pd.DataFrame,
    features: pd.DataFrame,
    feature_set: str,
    split_name: str,
    folds: list[list[int]],
) -> list[FoldResult]:
    y = train[TARGET].to_numpy(dtype=float)
    scenario_ids = train["scenario_id"].astype(str).to_numpy()
    layout_ids = train["layout_id"].astype(str).to_numpy()
    all_indices = np.arange(len(train))
    results: list[FoldResult] = []

    for fold, valid_indices_list in enumerate(folds, start=1):
        valid_indices = np.array(valid_indices_list, dtype=int)
        train_indices = np.setdiff1d(all_indices, valid_indices, assume_unique=False)

        model = LGBMRegressor(**LGBM_BASELINE_PARAMS)
        model.fit(
            features.iloc[train_indices],
            y[train_indices],
            eval_set=[(features.iloc[valid_indices], y[valid_indices])],
            eval_metric="mae",
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )

        prediction = model.predict(features.iloc[valid_indices], num_iteration=model.best_iteration_)
        train_scenarios = set(scenario_ids[train_indices])
        valid_scenarios = set(scenario_ids[valid_indices])
        train_layouts = set(layout_ids[train_indices])
        valid_layouts = set(layout_ids[valid_indices])

        result = FoldResult(
            experiment="EXP-003",
            feature_set=feature_set,
            split=split_name,
            fold=fold,
            train_rows=len(train_indices),
            valid_rows=len(valid_indices),
            scenario_overlap=len(train_scenarios & valid_scenarios),
            layout_overlap=len(train_layouts & valid_layouts),
            feature_count=features.shape[1],
            best_iteration=int(model.best_iteration_ or LGBM_BASELINE_PARAMS["n_estimators"]),
            valid_mae=mae(y[valid_indices], prediction),
        )
        results.append(result)
        print(
            f"{feature_set} | {split_name} | fold {fold}: "
            f"mae={result.valid_mae:.6f}, best_iter={result.best_iteration}",
            flush=True,
        )

    return results


def summarize(results: list[FoldResult]) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    keys = sorted({(result.feature_set, result.split) for result in results})

    for feature_set, split in keys:
        matching = [
            result for result in results if result.feature_set == feature_set and result.split == split
        ]
        total_valid_rows = sum(result.valid_rows for result in matching)
        fold_maes = [result.valid_mae for result in matching]
        rows.append(
            {
                "feature_set": feature_set,
                "split": split,
                "folds": len(matching),
                "feature_count": matching[0].feature_count,
                "weighted_mae": sum(
                    result.valid_mae * result.valid_rows for result in matching
                )
                / total_valid_rows,
                "std_fold_mae": float(np.std(fold_maes, ddof=0)),
                "min_fold_mae": min(fold_maes),
                "max_fold_mae": max(fold_maes),
                "mean_best_iteration": float(np.mean([r.best_iteration for r in matching])),
                "mean_scenario_overlap": float(np.mean([r.scenario_overlap for r in matching])),
                "mean_layout_overlap": float(np.mean([r.layout_overlap for r in matching])),
            }
        )

    return rows


def deltas(summary_rows: list[dict[str, float | int | str]]) -> list[dict[str, float | str]]:
    by_key = {(row["feature_set"], row["split"]): row for row in summary_rows}
    rows: list[dict[str, float | str]] = []

    for split in sorted({str(row["split"]) for row in summary_rows}):
        base = by_key[("FS-02_operation_layout", split)]
        queue = by_key[("FS-03_operation_layout_queue", split)]
        rows.append(
            {
                "split": split,
                "fs02_mae": float(base["weighted_mae"]),
                "fs03_mae": float(queue["weighted_mae"]),
                "delta_fs03_minus_fs02": float(queue["weighted_mae"])
                - float(base["weighted_mae"]),
            }
        )

    return rows


def write_outputs(results: list[FoldResult]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    result_rows = [asdict(result) for result in results]
    summary_rows = summarize(results)
    delta_rows = deltas(summary_rows)

    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "EXP-003",
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "model": "LGBMRegressor",
        "model_params": LGBM_BASELINE_PARAMS,
        "environment": package_versions(),
        "summary": summary_rows,
        "deltas": delta_rows,
        "folds": result_rows,
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")

    lines = [
        "# EXP-003 Queue Ratio Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        "- model: `LGBMRegressor`",
        f"- n_splits: `{N_SPLITS}`",
        f"- random_state: `{RANDOM_STATE}`",
        "",
        "## Split Summary",
        "",
        "| feature_set | split | features | weighted_mae | std_fold_mae | min_fold_mae | max_fold_mae | mean_best_iter |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in summary_rows:
        lines.append(
            "| "
            f"{row['feature_set']} | "
            f"{row['split']} | "
            f"{row['feature_count']} | "
            f"{row['weighted_mae']:.6f} | "
            f"{row['std_fold_mae']:.6f} | "
            f"{row['min_fold_mae']:.6f} | "
            f"{row['max_fold_mae']:.6f} | "
            f"{row['mean_best_iteration']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## FS-03 Delta",
            "",
            "| split | FS-02 MAE | FS-03 MAE | delta FS-03 - FS-02 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    for row in delta_rows:
        lines.append(
            "| "
            f"{row['split']} | "
            f"{row['fs02_mae']:.6f} | "
            f"{row['fs03_mae']:.6f} | "
            f"{row['delta_fs03_minus_fs02']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Fold Details",
            "",
            "| feature_set | split | fold | valid_mae | best_iter | scenario_overlap | layout_overlap |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for result in results:
        lines.append(
            "| "
            f"{result.feature_set} | "
            f"{result.split} | "
            f"{result.fold} | "
            f"{result.valid_mae:.6f} | "
            f"{result.best_iteration} | "
            f"{result.scenario_overlap} | "
            f"{result.layout_overlap} |"
        )

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("Loading data", flush=True)
    train = pd.read_csv(TRAIN_PATH)
    layout = pd.read_csv(LAYOUT_PATH)

    operation_cols = operation_feature_columns(train)
    fs02, _ = build_operation_with_layout(train, layout, operation_cols=operation_cols)
    fs03, _ = build_operation_with_layout_queue(train, layout, operation_cols=operation_cols)
    feature_sets = {
        "FS-02_operation_layout": fs02,
        "FS-03_operation_layout_queue": fs03,
    }
    splits = build_splits(train)

    results: list[FoldResult] = []
    for feature_set, features in feature_sets.items():
        print(f"\nFeature set: {feature_set} ({features.shape[1]} columns)", flush=True)
        for split_name, folds in splits.items():
            print(f"Split: {split_name}", flush=True)
            results.extend(evaluate_feature_set(train, features, feature_set, split_name, folds))

    write_outputs(results)
    print("", flush=True)
    print(f"Wrote {SUMMARY_CSV.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}", flush=True)
    print("", flush=True)
    print("Deltas", flush=True)
    for row in deltas(summarize(results)):
        print(
            f"- {row['split']}: FS-03 - FS-02 = "
            f"{row['delta_fs03_minus_fs02']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
