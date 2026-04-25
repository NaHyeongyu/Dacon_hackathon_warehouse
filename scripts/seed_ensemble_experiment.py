from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import asdict, dataclass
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

from src.config import (  # noqa: E402
    LAYOUT_PATH,
    N_SPLITS,
    RANDOM_STATE,
    SAMPLE_SUBMISSION_PATH,
    TARGET,
    TEST_PATH,
    TRAIN_PATH,
)
from src.features import (  # noqa: E402
    SCENARIO_CONTEXT_CORE_COLUMNS,
    build_operation_with_layout_queue,
    build_operation_with_layout_queue_time_context,
    operation_feature_columns,
)
from src.modeling import LGBM_BASELINE_PARAMS, mae, package_versions  # noqa: E402
from src.paths import SUBMISSION_DIR  # noqa: E402
from src.splits import group_kfold_indices  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
ROOT_SUBMISSION_PATH = PROJECT_ROOT / "submission.csv"

FEATURE_SET_KEY = os.environ.get("FEATURE_SET", "fs03").lower()
if FEATURE_SET_KEY not in {"fs03", "fs04", "fs04_core15"}:
    raise ValueError("FEATURE_SET must be one of 'fs03', 'fs04', or 'fs04_core15'")

EXPERIMENT_NAMES = {
    "fs03": "EXP-006",
    "fs04": "EXP-007",
    "fs04_core15": "EXP-009",
}
FEATURE_SET_NAMES = {
    "fs03": "FS-03_operation_layout_queue",
    "fs04": "FS-04_operation_layout_queue_time_context",
    "fs04_core15": "FS-04_core15_operation_layout_queue_time_context",
}
SUMMARY_STEMS = {
    "fs03": "seed_ensemble_summary",
    "fs04": "scenario_context_seed_ensemble_summary",
    "fs04_core15": "scenario_context_core15_seed_ensemble_summary",
}
SUBMISSION_NAMES = {
    "fs03": "submission_exp006_fs03_l1_seed_ensemble.csv",
    "fs04": "submission_exp007_fs04_l1_seed_ensemble.csv",
    "fs04_core15": "submission_exp009_fs04_core15_l1_seed_ensemble.csv",
}
EXPERIMENT_NAME = EXPERIMENT_NAMES[FEATURE_SET_KEY]
FEATURE_SET_NAME = FEATURE_SET_NAMES[FEATURE_SET_KEY]
SUMMARY_STEM = SUMMARY_STEMS[FEATURE_SET_KEY]
SUMMARY_CSV = REPORT_DIR / f"{SUMMARY_STEM}.csv"
SUMMARY_JSON = REPORT_DIR / f"{SUMMARY_STEM}.json"
SUMMARY_MD = REPORT_DIR / f"{SUMMARY_STEM}.md"
SUBMISSION_PATH = SUBMISSION_DIR / SUBMISSION_NAMES[FEATURE_SET_KEY]

SEEDS = [42, 2024, 2025, 3407, 777]
BASELINE_L1_OOF = 9.147907
BASELINE_L1_PUBLIC = 10.653710
CURRENT_BEST_SCENARIO_MAE = 8.799663
CURRENT_BEST_PUBLIC = 10.2519772928


@dataclass(frozen=True)
class FoldResult:
    split: str
    seed: int
    fold: int
    train_rows: int
    valid_rows: int
    best_iteration: int
    valid_mae_raw: float
    valid_mae_clip0: float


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


def model_params(seed: int) -> dict[str, Any]:
    params = dict(LGBM_BASELINE_PARAMS)
    params.update(
        {
            "objective": "regression_l1",
            "random_state": seed,
            "bagging_seed": seed,
            "feature_fraction_seed": seed,
            "data_random_seed": seed,
        }
    )
    return params


def build_splits(train: pd.DataFrame) -> dict[str, list[list[int]]]:
    scenario_ids = train["scenario_id"].astype(str).tolist()
    layout_ids = train["layout_id"].astype(str).tolist()
    return {
        "scenario_group_kfold": group_kfold_indices(scenario_ids, N_SPLITS, RANDOM_STATE),
        "layout_group_holdout": group_kfold_indices(layout_ids, N_SPLITS, RANDOM_STATE),
    }


def make_feature_matrix(
    data: pd.DataFrame,
    layout: pd.DataFrame,
    operation_cols: list[str],
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    if FEATURE_SET_KEY == "fs03":
        return build_operation_with_layout_queue(
            data,
            layout,
            operation_cols=operation_cols,
            feature_columns=feature_columns,
        )
    if FEATURE_SET_KEY == "fs04":
        return build_operation_with_layout_queue_time_context(
            data,
            layout,
            operation_cols=operation_cols,
            feature_columns=feature_columns,
        )
    if FEATURE_SET_KEY == "fs04_core15":
        return build_operation_with_layout_queue_time_context(
            data,
            layout,
            operation_cols=operation_cols,
            feature_columns=feature_columns,
            context_columns=SCENARIO_CONTEXT_CORE_COLUMNS,
        )
    raise ValueError(f"Unsupported FEATURE_SET: {FEATURE_SET_KEY}")


def fold_maes(y: np.ndarray, prediction: np.ndarray, folds: list[list[int]]) -> list[float]:
    values: list[float] = []
    for valid_indices_list in folds:
        valid_indices = np.array(valid_indices_list, dtype=int)
        values.append(mae(y[valid_indices], prediction[valid_indices]))
    return values


def target_tail_stats(y: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    residual = prediction - y
    p90_mask = y >= np.quantile(y, 0.90)
    p95_mask = y >= np.quantile(y, 0.95)
    return {
        "p90_plus_rows": int(p90_mask.sum()),
        "p90_plus_mae": mae(y[p90_mask], prediction[p90_mask]),
        "p90_plus_bias": float(np.mean(residual[p90_mask])),
        "p95_plus_rows": int(p95_mask.sum()),
        "p95_plus_mae": mae(y[p95_mask], prediction[p95_mask]),
        "p95_plus_bias": float(np.mean(residual[p95_mask])),
    }


def train_seed(
    train: pd.DataFrame,
    features: pd.DataFrame,
    test_features: pd.DataFrame | None,
    split_name: str,
    folds: list[list[int]],
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None, list[FoldResult]]:
    y = train[TARGET].to_numpy(dtype=float)
    all_indices = np.arange(len(train))
    params = model_params(seed)
    oof_raw = np.zeros(len(train), dtype=float)
    test_raw = np.zeros(len(test_features), dtype=float) if test_features is not None else None
    fold_results: list[FoldResult] = []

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

        valid_pred = model.predict(features.iloc[valid_indices], num_iteration=model.best_iteration_)
        oof_raw[valid_indices] = valid_pred
        if test_features is not None and test_raw is not None:
            test_raw += model.predict(test_features, num_iteration=model.best_iteration_) / N_SPLITS

        fold_result = FoldResult(
            split=split_name,
            seed=seed,
            fold=fold,
            train_rows=len(train_indices),
            valid_rows=len(valid_indices),
            best_iteration=int(model.best_iteration_ or params["n_estimators"]),
            valid_mae_raw=mae(y[valid_indices], valid_pred),
            valid_mae_clip0=mae(y[valid_indices], np.maximum(valid_pred, 0)),
        )
        fold_results.append(fold_result)
        print(
            f"{split_name} | seed {seed} | fold {fold}: "
            f"clip0_mae={fold_result.valid_mae_clip0:.6f}, "
            f"best_iter={fold_result.best_iteration}",
            flush=True,
        )

    return oof_raw, test_raw, fold_results


def summarize_split(
    y: np.ndarray,
    folds: list[list[int]],
    split_name: str,
    seed_oofs: dict[int, np.ndarray],
    seed_tests: dict[int, np.ndarray],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for seed, oof_raw in seed_oofs.items():
        oof_clip0 = np.maximum(oof_raw, 0)
        oof_q = quantiles(oof_clip0)
        folds_mae = fold_maes(y, oof_clip0, folds)
        row = {
            "split": split_name,
            "seed_label": str(seed),
            "seed_count": 1,
            "mae_raw": mae(y, oof_raw),
            "mae_clip0": mae(y, oof_clip0),
            "delta_vs_baseline_l1": mae(y, oof_clip0) - BASELINE_L1_OOF
            if split_name == "scenario_group_kfold"
            else None,
            "delta_vs_current_best_scenario": mae(y, oof_clip0) - CURRENT_BEST_SCENARIO_MAE
            if split_name == "scenario_group_kfold"
            else None,
            "std_fold_mae": float(np.std(folds_mae, ddof=0)),
            "prediction_mean": oof_q["mean"],
            "prediction_p50": oof_q["p50"],
            "prediction_p95": oof_q["p95"],
            "prediction_p99": oof_q["p99"],
            **target_tail_stats(y, oof_clip0),
        }
        if seed in seed_tests:
            test_q = quantiles(np.maximum(seed_tests[seed], 0))
            row.update(
                {
                    "test_mean": test_q["mean"],
                    "test_p50": test_q["p50"],
                    "test_p95": test_q["p95"],
                    "test_p99": test_q["p99"],
                    "test_max": test_q["max"],
                }
            )
        else:
            row.update(
                {
                    "test_mean": None,
                    "test_p50": None,
                    "test_p95": None,
                    "test_p99": None,
                    "test_max": None,
                }
            )
        rows.append(row)

    ensemble_oof_raw = np.mean(list(seed_oofs.values()), axis=0)
    ensemble_oof_clip0 = np.maximum(ensemble_oof_raw, 0)
    ensemble_q = quantiles(ensemble_oof_clip0)
    ensemble_folds_mae = fold_maes(y, ensemble_oof_clip0, folds)
    ensemble_row = {
        "split": split_name,
        "seed_label": "ensemble",
        "seed_count": len(seed_oofs),
        "mae_raw": mae(y, ensemble_oof_raw),
        "mae_clip0": mae(y, ensemble_oof_clip0),
        "delta_vs_baseline_l1": mae(y, ensemble_oof_clip0) - BASELINE_L1_OOF
        if split_name == "scenario_group_kfold"
        else None,
        "delta_vs_current_best_scenario": mae(y, ensemble_oof_clip0) - CURRENT_BEST_SCENARIO_MAE
        if split_name == "scenario_group_kfold"
        else None,
        "std_fold_mae": float(np.std(ensemble_folds_mae, ddof=0)),
        "prediction_mean": ensemble_q["mean"],
        "prediction_p50": ensemble_q["p50"],
        "prediction_p95": ensemble_q["p95"],
        "prediction_p99": ensemble_q["p99"],
        **target_tail_stats(y, ensemble_oof_clip0),
    }
    if seed_tests:
        ensemble_test_raw = np.mean(list(seed_tests.values()), axis=0)
        test_q = quantiles(np.maximum(ensemble_test_raw, 0))
        ensemble_row.update(
            {
                "test_mean": test_q["mean"],
                "test_p50": test_q["p50"],
                "test_p95": test_q["p95"],
                "test_p99": test_q["p99"],
                "test_max": test_q["max"],
            }
        )
    else:
        ensemble_row.update(
            {
                "test_mean": None,
                "test_p50": None,
                "test_p95": None,
                "test_p99": None,
                "test_max": None,
            }
        )
    rows.append(ensemble_row)
    return rows


def write_submission(
    test: pd.DataFrame,
    sample_submission: pd.DataFrame,
    prediction: np.ndarray,
    write_root: bool,
) -> None:
    if not sample_submission["ID"].equals(test["ID"]):
        raise ValueError("sample_submission IDs do not match test IDs")
    if len(prediction) != len(test):
        raise ValueError("Prediction length does not match test rows")

    submission = sample_submission.copy()
    submission[TARGET] = np.maximum(prediction, 0)
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    submission.to_csv(SUBMISSION_PATH, index=False, encoding="utf-8")
    if write_root:
        submission.to_csv(ROOT_SUBMISSION_PATH, index=False, encoding="utf-8")


def write_outputs(
    fold_results: list[FoldResult],
    summary_rows: list[dict[str, Any]],
    write_root_submission: bool,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    fold_rows = [asdict(result) for result in fold_results]

    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": EXPERIMENT_NAME,
        "target": TARGET,
        "feature_set": FEATURE_SET_NAME,
        "objective_name": "regression_l1",
        "seeds": SEEDS,
        "baseline_l1_oof": BASELINE_L1_OOF,
        "baseline_l1_public": BASELINE_L1_PUBLIC,
        "current_best_scenario_mae": CURRENT_BEST_SCENARIO_MAE,
        "current_best_public": CURRENT_BEST_PUBLIC,
        "submission_path": str(SUBMISSION_PATH.relative_to(PROJECT_ROOT)),
        "root_submission_path": str(ROOT_SUBMISSION_PATH.relative_to(PROJECT_ROOT))
        if write_root_submission
        else None,
        "write_root_submission": write_root_submission,
        "environment": package_versions(),
        "summary": summary_rows,
        "folds": fold_rows,
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")

    scenario_rows = [
        row for row in summary_rows if row["split"] == "scenario_group_kfold"
    ]
    layout_rows = [row for row in summary_rows if row["split"] == "layout_group_holdout"]
    scenario_ensemble = next(row for row in scenario_rows if row["seed_label"] == "ensemble")
    layout_ensemble = next(row for row in layout_rows if row["seed_label"] == "ensemble")

    lines = [
        f"# {EXPERIMENT_NAME} Seed Ensemble Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        f"- feature_set: `{FEATURE_SET_NAME}`",
        "- objective_name: `regression_l1`",
        f"- seeds: `{SEEDS}`",
        f"- baseline_l1_oof: `{BASELINE_L1_OOF:.6f}`",
        f"- baseline_l1_public: `{BASELINE_L1_PUBLIC:.6f}`",
        f"- current_best_scenario_mae: `{CURRENT_BEST_SCENARIO_MAE:.6f}`",
        f"- current_best_public: `{CURRENT_BEST_PUBLIC:.10f}`",
        f"- ensemble_scenario_mae: `{scenario_ensemble['mae_clip0']:.6f}`",
        f"- ensemble_layout_mae: `{layout_ensemble['mae_clip0']:.6f}`",
        f"- write_root_submission: `{write_root_submission}`",
        "",
        "## Summary",
        "",
        "| split | seed | seed_count | mae_clip0 | delta_vs_l1 | delta_vs_current | std_fold | pred_p99 | test_mean | test_p50 | test_p95 | test_p99 | test_max |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in summary_rows:
        delta = row["delta_vs_baseline_l1"]
        delta_text = f"{delta:.6f}" if delta is not None else ""
        delta_current = row["delta_vs_current_best_scenario"]
        delta_current_text = f"{delta_current:.6f}" if delta_current is not None else ""
        test_mean = f"{row['test_mean']:.6f}" if row["test_mean"] is not None else ""
        test_p50 = f"{row['test_p50']:.6f}" if row["test_p50"] is not None else ""
        test_p95 = f"{row['test_p95']:.6f}" if row["test_p95"] is not None else ""
        test_p99 = f"{row['test_p99']:.6f}" if row["test_p99"] is not None else ""
        test_max = f"{row['test_max']:.6f}" if row["test_max"] is not None else ""
        lines.append(
            "| "
            f"{row['split']} | "
            f"{row['seed_label']} | "
            f"{row['seed_count']} | "
            f"{row['mae_clip0']:.6f} | "
            f"{delta_text} | "
            f"{delta_current_text} | "
            f"{row['std_fold_mae']:.6f} | "
            f"{row['prediction_p99']:.6f} | "
            f"{test_mean} | "
            f"{test_p50} | "
            f"{test_p95} | "
            f"{test_p99} | "
            f"{test_max} |"
        )

    lines.extend(
        [
            "",
            "## Decision Notes",
            "",
        ]
    )
    if write_root_submission:
        lines.append("- Seed ensemble improved or matched the current best local scenario MAE, so root `submission.csv` was updated.")
    else:
        lines.append("- Seed ensemble did not improve the current best local scenario MAE, so root `submission.csv` was not updated.")

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("Loading data", flush=True)
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    layout = pd.read_csv(LAYOUT_PATH)
    sample_submission = pd.read_csv(SAMPLE_SUBMISSION_PATH)

    print(f"Building {FEATURE_SET_NAME} features", flush=True)
    operation_cols = operation_feature_columns(train)
    x_train, feature_cols = make_feature_matrix(
        train,
        layout,
        operation_cols=operation_cols,
    )
    x_test, test_feature_cols = make_feature_matrix(
        test,
        layout,
        operation_cols=operation_cols,
        feature_columns=feature_cols,
    )
    if feature_cols != test_feature_cols:
        raise ValueError("Train/test feature columns are not aligned")
    if np.isinf(x_train.select_dtypes(include=[np.number]).to_numpy()).any():
        raise ValueError("Train feature matrix contains inf values")
    if np.isinf(x_test.select_dtypes(include=[np.number]).to_numpy()).any():
        raise ValueError("Test feature matrix contains inf values")
    print(f"Feature count: {len(feature_cols)}", flush=True)

    splits = build_splits(train)
    y = train[TARGET].to_numpy(dtype=float)
    fold_results: list[FoldResult] = []
    summary_rows: list[dict[str, Any]] = []
    scenario_test_predictions: dict[int, np.ndarray] = {}
    scenario_oofs: dict[int, np.ndarray] = {}

    for split_name, folds in splits.items():
        print(f"\nSplit: {split_name}", flush=True)
        split_oofs: dict[int, np.ndarray] = {}
        split_tests: dict[int, np.ndarray] = {}
        for seed in SEEDS:
            print(f"Seed: {seed}", flush=True)
            test_features = x_test if split_name == "scenario_group_kfold" else None
            oof_raw, test_raw, seed_fold_results = train_seed(
                train=train,
                features=x_train,
                test_features=test_features,
                split_name=split_name,
                folds=folds,
                seed=seed,
            )
            fold_results.extend(seed_fold_results)
            split_oofs[seed] = oof_raw
            if test_raw is not None:
                split_tests[seed] = test_raw

        if split_name == "scenario_group_kfold":
            scenario_oofs = split_oofs
            scenario_test_predictions = split_tests

        summary_rows.extend(
            summarize_split(
                y=y,
                folds=folds,
                split_name=split_name,
                seed_oofs=split_oofs,
                seed_tests=split_tests,
            )
        )

    scenario_ensemble_oof = np.mean(list(scenario_oofs.values()), axis=0)
    scenario_ensemble_clip = np.maximum(scenario_ensemble_oof, 0)
    ensemble_mae = mae(y, scenario_ensemble_clip)
    write_root_submission = ensemble_mae <= CURRENT_BEST_SCENARIO_MAE
    ensemble_test_raw = np.mean(list(scenario_test_predictions.values()), axis=0)
    write_submission(test, sample_submission, ensemble_test_raw, write_root_submission)
    write_outputs(fold_results, summary_rows, write_root_submission)

    print("", flush=True)
    print(f"Ensemble scenario MAE: {ensemble_mae:.6f}", flush=True)
    print(f"Current best scenario MAE: {CURRENT_BEST_SCENARIO_MAE:.6f}", flush=True)
    print(f"Write root submission: {write_root_submission}", flush=True)
    print(f"Wrote {SUBMISSION_PATH.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_CSV.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
