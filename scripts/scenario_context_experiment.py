from __future__ import annotations

import csv
import json
import sys
from collections.abc import Callable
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

from src.config import LAYOUT_PATH, N_SPLITS, RANDOM_STATE, TARGET, TRAIN_PATH  # noqa: E402
from src.features import (  # noqa: E402
    build_operation_with_layout_queue,
    build_operation_with_layout_queue_time_context,
    operation_feature_columns,
)
from src.modeling import LGBM_BASELINE_PARAMS, mae, package_versions  # noqa: E402
from src.splits import group_kfold_indices  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
SUMMARY_CSV = REPORT_DIR / "scenario_context_summary.csv"
SUMMARY_JSON = REPORT_DIR / "scenario_context_summary.json"
SUMMARY_MD = REPORT_DIR / "scenario_context_summary.md"

CURRENT_BEST_EXPERIMENT = "EXP-007 FS-04 regression_l1 seed ensemble"
CURRENT_BEST_SCENARIO_MAE = 8.799663
CURRENT_BEST_PUBLIC = 10.2519772928

FeatureBuilder = Callable[
    [pd.DataFrame, pd.DataFrame, list[str] | None, list[str] | None],
    tuple[pd.DataFrame, list[str]],
]

FEATURE_BUILDERS: list[tuple[str, FeatureBuilder]] = [
    ("FS-03_operation_layout_queue", build_operation_with_layout_queue),
    ("FS-04_operation_layout_queue_time_context", build_operation_with_layout_queue_time_context),
]


@dataclass(frozen=True)
class FoldResult:
    experiment: str
    feature_set: str
    objective_name: str
    split: str
    fold: int
    train_rows: int
    valid_rows: int
    scenario_overlap: int
    layout_overlap: int
    feature_count: int
    best_iteration: int
    valid_mae_raw: float
    valid_mae_clip0: float
    prediction_mean: float
    prediction_p50: float
    prediction_p95: float
    prediction_p99: float


def quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
        "p25": float(np.quantile(values, 0.25)),
        "p50": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
    }


def model_params() -> dict[str, Any]:
    params = dict(LGBM_BASELINE_PARAMS)
    params.update({"objective": "regression_l1"})
    return params


def build_splits(train: pd.DataFrame) -> dict[str, list[list[int]]]:
    scenario_ids = train["scenario_id"].astype(str).tolist()
    layout_ids = train["layout_id"].astype(str).tolist()
    return {
        "scenario_group_kfold": group_kfold_indices(scenario_ids, N_SPLITS, RANDOM_STATE),
        "layout_group_holdout": group_kfold_indices(layout_ids, N_SPLITS, RANDOM_STATE),
    }


def assert_feature_matrix(name: str, features: pd.DataFrame) -> None:
    numeric = features.select_dtypes(include=[np.number])
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError(f"{name} contains inf values")


def evaluate_feature_set(
    train: pd.DataFrame,
    features: pd.DataFrame,
    feature_set: str,
    split_name: str,
    folds: list[list[int]],
) -> tuple[list[FoldResult], np.ndarray]:
    y = train[TARGET].to_numpy(dtype=float)
    scenario_ids = train["scenario_id"].astype(str).to_numpy()
    layout_ids = train["layout_id"].astype(str).to_numpy()
    all_indices = np.arange(len(train))
    params = model_params()
    oof_raw = np.zeros(len(train), dtype=float)
    results: list[FoldResult] = []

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
        oof_raw[valid_indices] = prediction
        prediction_clip0 = np.maximum(prediction, 0)
        prediction_q = quantiles(prediction_clip0)

        train_scenarios = set(scenario_ids[train_indices])
        valid_scenarios = set(scenario_ids[valid_indices])
        train_layouts = set(layout_ids[train_indices])
        valid_layouts = set(layout_ids[valid_indices])

        result = FoldResult(
            experiment="EXP-007",
            feature_set=feature_set,
            objective_name="regression_l1",
            split=split_name,
            fold=fold,
            train_rows=len(train_indices),
            valid_rows=len(valid_indices),
            scenario_overlap=len(train_scenarios & valid_scenarios),
            layout_overlap=len(train_layouts & valid_layouts),
            feature_count=features.shape[1],
            best_iteration=int(model.best_iteration_ or params["n_estimators"]),
            valid_mae_raw=mae(y[valid_indices], prediction),
            valid_mae_clip0=mae(y[valid_indices], prediction_clip0),
            prediction_mean=prediction_q["mean"],
            prediction_p50=prediction_q["p50"],
            prediction_p95=prediction_q["p95"],
            prediction_p99=prediction_q["p99"],
        )
        results.append(result)
        print(
            f"{feature_set} | {split_name} | fold {fold}: "
            f"clip0_mae={result.valid_mae_clip0:.6f}, "
            f"best_iter={result.best_iteration}",
            flush=True,
        )

    return results, oof_raw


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


def summarize(results: list[FoldResult], oofs: dict[tuple[str, str], np.ndarray], y: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    keys = sorted({(result.feature_set, result.split) for result in results})

    for feature_set, split in keys:
        matching = [
            result for result in results if result.feature_set == feature_set and result.split == split
        ]
        total_valid_rows = sum(result.valid_rows for result in matching)
        weighted_raw = (
            sum(result.valid_mae_raw * result.valid_rows for result in matching) / total_valid_rows
        )
        weighted_clip0 = (
            sum(result.valid_mae_clip0 * result.valid_rows for result in matching) / total_valid_rows
        )
        fold_maes = [result.valid_mae_clip0 for result in matching]
        oof_clip0 = np.maximum(oofs[(feature_set, split)], 0)
        oof_q = quantiles(oof_clip0)
        rows.append(
            {
                "feature_set": feature_set,
                "split": split,
                "folds": len(matching),
                "feature_count": matching[0].feature_count,
                "weighted_mae_raw": weighted_raw,
                "weighted_mae_clip0": weighted_clip0,
                "std_fold_mae_clip0": float(np.std(fold_maes, ddof=0)),
                "mean_best_iteration": float(np.mean([r.best_iteration for r in matching])),
                "prediction_mean": oof_q["mean"],
                "prediction_p50": oof_q["p50"],
                "prediction_p95": oof_q["p95"],
                "prediction_p99": oof_q["p99"],
                **target_tail_stats(y, oof_clip0),
            }
        )

    baseline_by_split = {
        row["split"]: row
        for row in rows
        if row["feature_set"] == "FS-03_operation_layout_queue"
    }
    for row in rows:
        baseline = baseline_by_split[row["split"]]
        row["delta_vs_fs03"] = row["weighted_mae_clip0"] - baseline["weighted_mae_clip0"]
        row["delta_vs_current_best_scenario"] = (
            row["weighted_mae_clip0"] - CURRENT_BEST_SCENARIO_MAE
            if row["split"] == "scenario_group_kfold"
            else None
        )

    return rows


def write_outputs(
    fold_results: list[FoldResult],
    summary_rows: list[dict[str, Any]],
    oofs: dict[tuple[str, str], np.ndarray],
    y: np.ndarray,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "EXP-007",
        "purpose": "Compare FS-03 with current/past-only scenario time context features.",
        "target": TARGET,
        "objective_name": "regression_l1",
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "current_best_experiment": CURRENT_BEST_EXPERIMENT,
        "current_best_scenario_mae": CURRENT_BEST_SCENARIO_MAE,
        "current_best_public": CURRENT_BEST_PUBLIC,
        "environment": package_versions(),
        "summary": summary_rows,
        "folds": [asdict(result) for result in fold_results],
        "target_quantiles": quantiles(y),
        "oof_quantiles": {
            f"{feature_set}::{split}": quantiles(np.maximum(oof, 0))
            for (feature_set, split), oof in oofs.items()
        },
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")

    fs04_scenario = next(
        row
        for row in summary_rows
        if row["feature_set"] == "FS-04_operation_layout_queue_time_context"
        and row["split"] == "scenario_group_kfold"
    )
    fs04_layout = next(
        row
        for row in summary_rows
        if row["feature_set"] == "FS-04_operation_layout_queue_time_context"
        and row["split"] == "layout_group_holdout"
    )
    scenario_decision = (
        "candidate"
        if fs04_scenario["weighted_mae_clip0"] <= CURRENT_BEST_SCENARIO_MAE
        else "not_adopted_yet"
    )

    lines = [
        "# EXP-007 Scenario Time Context Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        "- objective_name: `regression_l1`",
        "- feature_under_test: `FS-04_operation_layout_queue_time_context`",
        "- rule: only row-order time index plus current/past lag, rolling, and expanding statistics are used.",
        f"- current_best: `{CURRENT_BEST_EXPERIMENT}`",
        f"- current_best_scenario_mae: `{CURRENT_BEST_SCENARIO_MAE:.6f}`",
        f"- current_best_public: `{CURRENT_BEST_PUBLIC:.10f}`",
        f"- fs04_scenario_mae: `{fs04_scenario['weighted_mae_clip0']:.6f}`",
        f"- fs04_layout_mae: `{fs04_layout['weighted_mae_clip0']:.6f}`",
        f"- decision_hint: `{scenario_decision}`",
        "",
        "## Summary",
        "",
        "| feature_set | split | features | mae_clip0 | delta_vs_fs03 | delta_vs_current_best | std_fold | pred_p50 | pred_p95 | pred_p99 | p95_tail_bias |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in summary_rows:
        delta_current = row["delta_vs_current_best_scenario"]
        delta_current_text = f"{delta_current:.6f}" if delta_current is not None else ""
        lines.append(
            "| "
            f"{row['feature_set']} | "
            f"{row['split']} | "
            f"{row['feature_count']} | "
            f"{row['weighted_mae_clip0']:.6f} | "
            f"{row['delta_vs_fs03']:.6f} | "
            f"{delta_current_text} | "
            f"{row['std_fold_mae_clip0']:.6f} | "
            f"{row['prediction_p50']:.6f} | "
            f"{row['prediction_p95']:.6f} | "
            f"{row['prediction_p99']:.6f} | "
            f"{row['p95_plus_bias']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Decision Notes",
            "",
        ]
    )
    if scenario_decision == "candidate":
        lines.append("- FS-04 beats the current best local scenario MAE, so the next step is an FS-04 seed ensemble submission candidate.")
    else:
        lines.append("- FS-04 does not beat the current best local scenario MAE yet, so root `submission.csv` should remain EXP-006.")
    lines.append("- This experiment intentionally avoids full-scenario future aggregates; that can be discussed separately as a higher-risk transductive idea.")

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("Loading data", flush=True)
    train = pd.read_csv(TRAIN_PATH)
    layout = pd.read_csv(LAYOUT_PATH)
    operation_cols = operation_feature_columns(train)
    splits = build_splits(train)
    y = train[TARGET].to_numpy(dtype=float)

    all_fold_results: list[FoldResult] = []
    oofs: dict[tuple[str, str], np.ndarray] = {}

    for feature_set, builder in FEATURE_BUILDERS:
        print(f"\nBuilding {feature_set}", flush=True)
        features, feature_cols = builder(
            train,
            layout,
            operation_cols=operation_cols,
            feature_columns=None,
        )
        assert_feature_matrix(feature_set, features)
        print(f"Feature count: {len(feature_cols)}", flush=True)

        for split_name, folds in splits.items():
            print(f"\nEvaluating {feature_set} | {split_name}", flush=True)
            fold_results, oof_raw = evaluate_feature_set(
                train=train,
                features=features,
                feature_set=feature_set,
                split_name=split_name,
                folds=folds,
            )
            all_fold_results.extend(fold_results)
            oofs[(feature_set, split_name)] = oof_raw

    summary_rows = summarize(all_fold_results, oofs, y)
    write_outputs(all_fold_results, summary_rows, oofs, y)

    print("", flush=True)
    for row in summary_rows:
        print(
            f"{row['feature_set']} | {row['split']}: "
            f"mae={row['weighted_mae_clip0']:.6f}, "
            f"delta_vs_fs03={row['delta_vs_fs03']:.6f}",
            flush=True,
        )
    print(f"Wrote {SUMMARY_CSV.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
