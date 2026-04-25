from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LAYOUT_PATH, N_SPLITS, RANDOM_STATE, TARGET, TRAIN_PATH  # noqa: E402
from src.features import build_operation_with_layout_queue, operation_feature_columns  # noqa: E402
from src.modeling import LGBM_BASELINE_PARAMS, mae, package_versions  # noqa: E402
from src.paths import SUBMISSION_DIR  # noqa: E402
from src.splits import group_kfold_indices  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
SUMMARY_CSV = REPORT_DIR / "blending_summary.csv"
SUMMARY_JSON = REPORT_DIR / "blending_summary.json"
SUMMARY_MD = REPORT_DIR / "blending_summary.md"

REGRESSION_SUBMISSION = SUBMISSION_DIR / "submission_exp003_fs03_lgbm.csv"
L1_SUBMISSION = SUBMISSION_DIR / "submission_exp004_fs03_regression_l1_lgbm.csv"

BLEND_WEIGHTS = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]

OBJECTIVE_CONFIGS = {
    "regression": {"objective": "regression"},
    "regression_l1": {"objective": "regression_l1"},
}


@dataclass(frozen=True)
class ObjectiveOof:
    objective_name: str
    split: str
    predictions: np.ndarray
    best_iterations: list[int]


def quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
        "p01": float(np.quantile(values, 0.01)),
        "p05": float(np.quantile(values, 0.05)),
        "p25": float(np.quantile(values, 0.25)),
        "p50": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
    }


def make_params(objective_name: str) -> dict[str, Any]:
    params = dict(LGBM_BASELINE_PARAMS)
    params.update(OBJECTIVE_CONFIGS[objective_name])
    return params


def build_splits(train: pd.DataFrame) -> dict[str, list[list[int]]]:
    scenario_ids = train["scenario_id"].astype(str).tolist()
    layout_ids = train["layout_id"].astype(str).tolist()
    return {
        "scenario_group_kfold": group_kfold_indices(scenario_ids, N_SPLITS, RANDOM_STATE),
        "layout_group_holdout": group_kfold_indices(layout_ids, N_SPLITS, RANDOM_STATE),
    }


def fit_oof(
    train: pd.DataFrame,
    features: pd.DataFrame,
    split_name: str,
    folds: list[list[int]],
    objective_name: str,
) -> ObjectiveOof:
    y = train[TARGET].to_numpy(dtype=float)
    all_indices = np.arange(len(train))
    params = make_params(objective_name)
    oof = np.zeros(len(train), dtype=float)
    best_iterations: list[int] = []

    for fold, valid_indices_list in enumerate(folds, start=1):
        valid_indices = np.array(valid_indices_list, dtype=int)
        train_indices = np.setdiff1d(all_indices, valid_indices, assume_unique=False)

        model = LGBMRegressor(**params)
        model.fit(
            features.iloc[train_indices],
            y[train_indices],
            eval_set=[(features.iloc[valid_indices], y[valid_indices])],
            eval_metric="mae",
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )

        prediction = model.predict(features.iloc[valid_indices], num_iteration=model.best_iteration_)
        oof[valid_indices] = prediction
        best_iteration = int(model.best_iteration_ or params["n_estimators"])
        best_iterations.append(best_iteration)
        print(
            f"{objective_name} | {split_name} | fold {fold}: "
            f"mae={mae(y[valid_indices], np.maximum(prediction, 0)):.6f}, "
            f"best_iter={best_iteration}",
            flush=True,
        )

    return ObjectiveOof(
        objective_name=objective_name,
        split=split_name,
        predictions=np.maximum(oof, 0),
        best_iterations=best_iterations,
    )


def fold_maes(
    y: np.ndarray,
    prediction: np.ndarray,
    folds: list[list[int]],
) -> list[float]:
    values: list[float] = []
    for valid_indices_list in folds:
        valid_indices = np.array(valid_indices_list, dtype=int)
        values.append(mae(y[valid_indices], prediction[valid_indices]))
    return values


def target_tail_stats(y: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    residual = prediction - y
    p90_mask = y >= np.quantile(y, 0.90)
    p95_mask = y >= np.quantile(y, 0.95)
    p99_mask = y >= np.quantile(y, 0.99)
    return {
        "p90_plus_rows": int(p90_mask.sum()),
        "p90_plus_mae": mae(y[p90_mask], prediction[p90_mask]),
        "p90_plus_bias": float(np.mean(residual[p90_mask])),
        "p95_plus_rows": int(p95_mask.sum()),
        "p95_plus_mae": mae(y[p95_mask], prediction[p95_mask]),
        "p95_plus_bias": float(np.mean(residual[p95_mask])),
        "p99_plus_rows": int(p99_mask.sum()),
        "p99_plus_mae": mae(y[p99_mask], prediction[p99_mask]),
        "p99_plus_bias": float(np.mean(residual[p99_mask])),
    }


def target_band_stats(y: np.ndarray, prediction: np.ndarray) -> list[dict[str, float | int | str]]:
    bands = [
        ("[0,5)", y < 5),
        ("[5,10)", (y >= 5) & (y < 10)),
        ("[10,20)", (y >= 10) & (y < 20)),
        ("[20,50)", (y >= 20) & (y < 50)),
        ("[50,inf)", y >= 50),
    ]
    rows: list[dict[str, float | int | str]] = []
    for label, mask in bands:
        if not np.any(mask):
            continue
        residual = prediction[mask] - y[mask]
        rows.append(
            {
                "target_band": label,
                "rows": int(mask.sum()),
                "mae": mae(y[mask], prediction[mask]),
                "bias": float(np.mean(residual)),
                "mean_target": float(np.mean(y[mask])),
                "mean_prediction": float(np.mean(prediction[mask])),
            }
        )
    return rows


def load_test_predictions() -> tuple[pd.Series, np.ndarray, np.ndarray]:
    regression = pd.read_csv(REGRESSION_SUBMISSION)
    l1 = pd.read_csv(L1_SUBMISSION)
    if not regression["ID"].equals(l1["ID"]):
        raise ValueError("Regression and L1 submission IDs are not aligned")
    return (
        regression["ID"],
        regression[TARGET].to_numpy(dtype=float),
        l1[TARGET].to_numpy(dtype=float),
    )


def evaluate_weights(
    train: pd.DataFrame,
    split_name: str,
    folds: list[list[int]],
    regression_oof: np.ndarray,
    l1_oof: np.ndarray,
    test_regression: np.ndarray,
    test_l1: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    y = train[TARGET].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    band_rows: list[dict[str, Any]] = []

    for weight in BLEND_WEIGHTS:
        prediction = (1.0 - weight) * l1_oof + weight * regression_oof
        test_prediction = (1.0 - weight) * test_l1 + weight * test_regression
        folds_mae = fold_maes(y, prediction, folds)
        pred_q = quantiles(prediction)
        test_q = quantiles(test_prediction)
        tail = target_tail_stats(y, prediction)

        rows.append(
            {
                "split": split_name,
                "weight_regression": weight,
                "weight_l1": 1.0 - weight,
                "mae": mae(y, prediction),
                "std_fold_mae": float(np.std(folds_mae, ddof=0)),
                "min_fold_mae": min(folds_mae),
                "max_fold_mae": max(folds_mae),
                "prediction_mean": pred_q["mean"],
                "prediction_p50": pred_q["p50"],
                "prediction_p95": pred_q["p95"],
                "prediction_p99": pred_q["p99"],
                "test_mean": test_q["mean"],
                "test_p50": test_q["p50"],
                "test_p95": test_q["p95"],
                "test_p99": test_q["p99"],
                "test_max": test_q["max"],
                **tail,
            }
        )

        for band_row in target_band_stats(y, prediction):
            band_rows.append(
                {
                    "split": split_name,
                    "weight_regression": weight,
                    **band_row,
                }
            )

    return rows, band_rows


def choose_candidate(summary_rows: list[dict[str, Any]]) -> dict[str, Any]:
    scenario_rows = [row for row in summary_rows if row["split"] == "scenario_group_kfold"]
    baseline = next(row for row in scenario_rows if row["weight_regression"] == 0.0)

    conservative = [
        row
        for row in scenario_rows
        if 0.0 < row["weight_regression"] <= 0.10
        and row["mae"] - baseline["mae"] <= 0.05
    ]
    if conservative:
        return min(conservative, key=lambda row: (row["mae"], row["weight_regression"]))

    return baseline


def write_outputs(
    objective_oofs: list[ObjectiveOof],
    summary_rows: list[dict[str, Any]],
    band_rows: list[dict[str, Any]],
    candidate: dict[str, Any],
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "EXP-005",
        "target": TARGET,
        "feature_set": "FS-03_operation_layout_queue",
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "model": "LGBMRegressor",
        "base_model_params": LGBM_BASELINE_PARAMS,
        "weights": BLEND_WEIGHTS,
        "regression_submission": str(REGRESSION_SUBMISSION.relative_to(PROJECT_ROOT)),
        "l1_submission": str(L1_SUBMISSION.relative_to(PROJECT_ROOT)),
        "environment": package_versions(),
        "objective_oofs": [
            {
                "objective_name": oof.objective_name,
                "split": oof.split,
                "mean_best_iteration": float(np.mean(oof.best_iterations)),
                "best_iterations": oof.best_iterations,
            }
            for oof in objective_oofs
        ],
        "summary": summary_rows,
        "band_summary": band_rows,
        "candidate": candidate,
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")

    scenario_rows = [row for row in summary_rows if row["split"] == "scenario_group_kfold"]
    layout_rows = [row for row in summary_rows if row["split"] == "layout_group_holdout"]
    baseline = next(row for row in scenario_rows if row["weight_regression"] == 0.0)

    lines = [
        "# EXP-005 Blending Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        "- feature_set: `FS-03_operation_layout_queue`",
        "- blend_formula: `(1 - w) * regression_l1 + w * regression`",
        f"- baseline_public_score: `10.653710`",
        f"- selected_candidate_weight: `{candidate['weight_regression']:.2f}`",
        f"- selected_candidate_scenario_mae: `{candidate['mae']:.6f}`",
        "",
        "## Weight Summary",
        "",
        "| w_regression | split | mae | delta_vs_l1 | std_fold | p90_bias | p95_bias | test_mean | test_p50 | test_p95 | test_p99 | test_max |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    baseline_by_split = {
        row["split"]: row for row in summary_rows if row["weight_regression"] == 0.0
    }
    for row in summary_rows:
        split_baseline = baseline_by_split[row["split"]]
        lines.append(
            "| "
            f"{row['weight_regression']:.2f} | "
            f"{row['split']} | "
            f"{row['mae']:.6f} | "
            f"{row['mae'] - split_baseline['mae']:.6f} | "
            f"{row['std_fold_mae']:.6f} | "
            f"{row['p90_plus_bias']:.6f} | "
            f"{row['p95_plus_bias']:.6f} | "
            f"{row['test_mean']:.6f} | "
            f"{row['test_p50']:.6f} | "
            f"{row['test_p95']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Scenario Ranking",
            "",
            "| rank | w_regression | scenario_mae | delta_vs_l1 | layout_mae | test_p99 | test_max |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    layout_by_weight = {row["weight_regression"]: row for row in layout_rows}
    ranked = sorted(scenario_rows, key=lambda row: row["mae"])
    for rank, row in enumerate(ranked, start=1):
        layout = layout_by_weight[row["weight_regression"]]
        lines.append(
            "| "
            f"{rank} | "
            f"{row['weight_regression']:.2f} | "
            f"{row['mae']:.6f} | "
            f"{row['mae'] - baseline['mae']:.6f} | "
            f"{layout['mae']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Decision Notes",
            "",
        ]
    )
    if candidate["weight_regression"] == 0.0:
        lines.extend(
            [
                "- Local validation did not find a conservative blend that improves or nearly preserves L1 MAE.",
                "- Keep `FS-03 + regression_l1` as the active submission baseline.",
            ]
        )
    else:
        lines.extend(
            [
                f"- Candidate weight is `w={candidate['weight_regression']:.2f}`.",
                "- This keeps local MAE close to L1 while restoring a small amount of tail prediction.",
            ]
        )

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("Loading data", flush=True)
    train = pd.read_csv(TRAIN_PATH)
    layout = pd.read_csv(LAYOUT_PATH)
    _, test_regression, test_l1 = load_test_predictions()

    print("Building FS-03 features", flush=True)
    operation_cols = operation_feature_columns(train)
    features, feature_cols = build_operation_with_layout_queue(
        train,
        layout,
        operation_cols=operation_cols,
    )
    if np.isinf(features.select_dtypes(include=[np.number]).to_numpy()).any():
        raise ValueError("Feature matrix contains inf values")
    print(f"Feature count: {len(feature_cols)}", flush=True)

    splits = build_splits(train)
    objective_oofs: list[ObjectiveOof] = []
    summary_rows: list[dict[str, Any]] = []
    band_rows: list[dict[str, Any]] = []

    for split_name, folds in splits.items():
        print(f"\nSplit: {split_name}", flush=True)
        regression_oof = fit_oof(train, features, split_name, folds, "regression")
        l1_oof = fit_oof(train, features, split_name, folds, "regression_l1")
        objective_oofs.extend([regression_oof, l1_oof])

        split_rows, split_band_rows = evaluate_weights(
            train=train,
            split_name=split_name,
            folds=folds,
            regression_oof=regression_oof.predictions,
            l1_oof=l1_oof.predictions,
            test_regression=test_regression,
            test_l1=test_l1,
        )
        summary_rows.extend(split_rows)
        band_rows.extend(split_band_rows)

    candidate = choose_candidate(summary_rows)
    write_outputs(objective_oofs, summary_rows, band_rows, candidate)

    print("", flush=True)
    print(f"Wrote {SUMMARY_CSV.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}", flush=True)
    print("", flush=True)
    print("Scenario MAE by weight", flush=True)
    for row in [row for row in summary_rows if row["split"] == "scenario_group_kfold"]:
        print(
            f"- w={row['weight_regression']:.2f}: mae={row['mae']:.6f}, "
            f"test_p99={row['test_p99']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
