from __future__ import annotations

import csv
import json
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

from src.config import LAYOUT_PATH, N_SPLITS, RANDOM_STATE, TARGET, TEST_PATH, TRAIN_PATH  # noqa: E402
from src.features import (  # noqa: E402
    SCENARIO_CONTEXT_CORE_COLUMNS,
    build_operation_with_layout_queue_time_context,
    operation_feature_columns,
)
from src.modeling import LGBM_BASELINE_PARAMS, mae, package_versions  # noqa: E402
from src.splits import group_kfold_indices  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
SUMMARY_CSV = REPORT_DIR / "error_diagnostics_summary.csv"
SUMMARY_JSON = REPORT_DIR / "error_diagnostics_summary.json"
SUMMARY_MD = REPORT_DIR / "error_diagnostics_summary.md"
OOF_CSV = REPORT_DIR / "error_diagnostics_oof.csv"
SCENARIO_CSV = REPORT_DIR / "error_diagnostics_scenario_summary.csv"
TEST_SHIFT_CSV = REPORT_DIR / "error_diagnostics_test_shift.csv"

EXPERIMENT_NAME = "EXP-010"
BASE_MODEL_NAME = "EXP-009 FS-04 core15 regression_l1 seed ensemble"
BASE_MODEL_PUBLIC = 10.2511186749
BASE_MODEL_SCENARIO_MAE = 8.792140
BASE_MODEL_LAYOUT_MAE = 8.798772
SEEDS = [42, 2024, 2025, 3407, 777]

PRESSURE_FEATURES = [
    "order_inflow_15m",
    "unique_sku_15m",
    "urgent_order_ratio",
    "robot_active",
    "robot_utilization",
    "low_battery_ratio",
    "charge_queue_length",
    "avg_charge_wait",
    "congestion_score",
    "max_zone_density",
    "blocked_path_15m",
    "fault_count_15m",
    "pack_utilization",
    "loading_dock_util",
    "orders_per_active_robot",
    "orders_per_pack_station",
    "battery_pressure",
    "pack_pressure",
]


@dataclass(frozen=True)
class FoldResult:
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


def build_features(
    data: pd.DataFrame,
    layout: pd.DataFrame,
    operation_cols: list[str],
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    return build_operation_with_layout_queue_time_context(
        data=data,
        layout=layout,
        operation_cols=operation_cols,
        feature_columns=feature_columns,
        context_columns=SCENARIO_CONTEXT_CORE_COLUMNS,
    )


def build_layout_type(data: pd.DataFrame, layout: pd.DataFrame) -> pd.Series:
    layout_type = layout[["layout_id", "layout_type"]].copy()
    merged = data[["layout_id"]].merge(layout_type, on="layout_id", how="left", validate="many_to_one")
    return merged["layout_type"].fillna("unknown")


def train_seed(
    y: np.ndarray,
    features: pd.DataFrame,
    test_features: pd.DataFrame,
    folds: list[list[int]],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[FoldResult]]:
    all_indices = np.arange(len(y))
    params = model_params(seed)
    oof_raw = np.zeros(len(y), dtype=float)
    test_raw = np.zeros(len(test_features), dtype=float)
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

        valid_prediction = model.predict(
            features.iloc[valid_indices],
            num_iteration=model.best_iteration_,
        )
        test_raw += model.predict(test_features, num_iteration=model.best_iteration_) / N_SPLITS
        oof_raw[valid_indices] = valid_prediction

        fold_result = FoldResult(
            seed=seed,
            fold=fold,
            train_rows=len(train_indices),
            valid_rows=len(valid_indices),
            best_iteration=int(model.best_iteration_ or params["n_estimators"]),
            valid_mae_raw=mae(y[valid_indices], valid_prediction),
            valid_mae_clip0=mae(y[valid_indices], np.maximum(valid_prediction, 0)),
        )
        fold_results.append(fold_result)
        print(
            f"seed {seed} | fold {fold}: "
            f"clip0_mae={fold_result.valid_mae_clip0:.6f}, "
            f"best_iter={fold_result.best_iteration}",
            flush=True,
        )

    return oof_raw, test_raw, fold_results


def quantile_band(series: pd.Series) -> pd.Series:
    band = pd.Series("missing", index=series.index, dtype=object)
    nonmissing = series.dropna()
    if nonmissing.nunique(dropna=True) <= 1:
        band.loc[nonmissing.index] = "single_value"
        return band
    codes = pd.qcut(
        nonmissing,
        q=[0.0, 0.25, 0.50, 0.75, 0.90, 1.0],
        labels=False,
        duplicates="drop",
    )
    band.loc[nonmissing.index] = codes.map(lambda value: f"q{int(value) + 1}")
    return band


def target_band(values: pd.Series) -> pd.Series:
    return pd.cut(
        values,
        bins=[-np.inf, 5, 10, 20, 50, np.inf],
        labels=["[0,5)", "[5,10)", "[10,20)", "[20,50)", "[50,inf)"],
        right=False,
    ).astype(str)


def group_metric_row(
    data: pd.DataFrame,
    diagnostic_type: str,
    group_name: str,
    group_value: Any,
) -> dict[str, Any]:
    y = data[TARGET].to_numpy(dtype=float)
    prediction = data["prediction"].to_numpy(dtype=float)
    residual = data["residual_pred_minus_true"].to_numpy(dtype=float)
    abs_error = data["abs_error"].to_numpy(dtype=float)
    y_q = quantiles(y)
    prediction_q = quantiles(prediction)
    abs_q = quantiles(abs_error)
    return {
        "diagnostic_type": diagnostic_type,
        "group_name": group_name,
        "group_value": str(group_value),
        "rows": int(len(data)),
        "mae": mae(y, prediction),
        "bias_pred_minus_true": float(np.mean(residual)),
        "median_residual": float(np.median(residual)),
        "abs_error_p90": abs_q["p90"],
        "abs_error_p95": abs_q["p95"],
        "target_mean": y_q["mean"],
        "target_p50": y_q["p50"],
        "target_p90": y_q["p90"],
        "target_p95": y_q["p95"],
        "target_p99": y_q["p99"],
        "prediction_mean": prediction_q["mean"],
        "prediction_p50": prediction_q["p50"],
        "prediction_p90": prediction_q["p90"],
        "prediction_p95": prediction_q["p95"],
        "prediction_p99": prediction_q["p99"],
    }


def add_group_metrics(
    rows: list[dict[str, Any]],
    diagnostics: pd.DataFrame,
    diagnostic_type: str,
    group_name: str,
    column: str,
    min_rows: int = 1,
) -> None:
    for group_value, group in diagnostics.groupby(column, dropna=False, sort=True):
        if len(group) < min_rows:
            continue
        rows.append(group_metric_row(group, diagnostic_type, group_name, group_value))


def build_diagnostics_frame(
    train: pd.DataFrame,
    layout: pd.DataFrame,
    features: pd.DataFrame,
    prediction: np.ndarray,
) -> pd.DataFrame:
    diagnostics = train[["ID", "scenario_id", "layout_id", TARGET]].copy()
    diagnostics["prediction"] = prediction
    diagnostics["residual_pred_minus_true"] = diagnostics["prediction"] - diagnostics[TARGET]
    diagnostics["residual_true_minus_pred"] = diagnostics[TARGET] - diagnostics["prediction"]
    diagnostics["abs_error"] = diagnostics["residual_pred_minus_true"].abs()
    diagnostics["scenario_time_idx"] = features["scenario_time_idx"].astype(int)
    diagnostics["target_band"] = target_band(diagnostics[TARGET])
    diagnostics["prediction_band"] = target_band(diagnostics["prediction"])
    diagnostics["layout_type"] = build_layout_type(train, layout)

    layout_counts = train.groupby("layout_id", sort=False).size()
    diagnostics["layout_train_rows"] = diagnostics["layout_id"].map(layout_counts).astype(int)
    diagnostics["layout_count_band"] = quantile_band(diagnostics["layout_train_rows"])

    for feature in PRESSURE_FEATURES:
        if feature in features.columns:
            diagnostics[feature] = features[feature]
            diagnostics[f"{feature}_band"] = quantile_band(features[feature])

    return diagnostics


def build_summary_rows(diagnostics: pd.DataFrame) -> list[dict[str, Any]]:
    rows = [group_metric_row(diagnostics, "overall", "all", "all")]
    add_group_metrics(rows, diagnostics, "time", "scenario_time_idx", "scenario_time_idx")
    add_group_metrics(rows, diagnostics, "target", "target_band", "target_band")
    add_group_metrics(rows, diagnostics, "prediction", "prediction_band", "prediction_band")
    add_group_metrics(rows, diagnostics, "layout", "layout_type", "layout_type")
    add_group_metrics(rows, diagnostics, "layout", "layout_count_band", "layout_count_band")

    for feature in PRESSURE_FEATURES:
        band_column = f"{feature}_band"
        if band_column in diagnostics.columns:
            add_group_metrics(
                rows,
                diagnostics,
                "feature_quantile",
                feature,
                band_column,
                min_rows=100,
            )

    return rows


def build_scenario_summary(diagnostics: pd.DataFrame) -> pd.DataFrame:
    grouped = diagnostics.groupby("scenario_id", sort=False)
    summary = grouped.agg(
        rows=("ID", "size"),
        layout_id=("layout_id", "first"),
        target_mean=(TARGET, "mean"),
        prediction_mean=("prediction", "mean"),
        abs_error_mean=("abs_error", "mean"),
        abs_error_max=("abs_error", "max"),
        bias_pred_minus_true=("residual_pred_minus_true", "mean"),
        target_max=(TARGET, "max"),
        prediction_max=("prediction", "max"),
    ).reset_index()
    return summary.sort_values("abs_error_mean", ascending=False)


def build_test_shift_rows(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    train_prediction: np.ndarray,
    test_prediction: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    feature_names = ["prediction", "scenario_time_idx", *PRESSURE_FEATURES]
    train_values = train_features.copy()
    test_values = test_features.copy()
    train_values["prediction"] = train_prediction
    test_values["prediction"] = test_prediction

    for feature in feature_names:
        if feature not in train_values.columns or feature not in test_values.columns:
            continue
        train_series = train_values[feature].dropna().to_numpy(dtype=float)
        test_series = test_values[feature].dropna().to_numpy(dtype=float)
        if len(train_series) == 0 or len(test_series) == 0:
            continue
        train_q = quantiles(train_series)
        test_q = quantiles(test_series)
        rows.append(
            {
                "feature": feature,
                "train_mean": train_q["mean"],
                "test_mean": test_q["mean"],
                "mean_delta_test_minus_train": test_q["mean"] - train_q["mean"],
                "train_p50": train_q["p50"],
                "test_p50": test_q["p50"],
                "p50_delta_test_minus_train": test_q["p50"] - train_q["p50"],
                "train_p90": train_q["p90"],
                "test_p90": test_q["p90"],
                "p90_delta_test_minus_train": test_q["p90"] - train_q["p90"],
                "train_p99": train_q["p99"],
                "test_p99": test_q["p99"],
                "p99_delta_test_minus_train": test_q["p99"] - train_q["p99"],
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(
    fold_results: list[FoldResult],
    summary_rows: list[dict[str, Any]],
    diagnostics: pd.DataFrame,
    scenario_summary: pd.DataFrame,
    test_shift_rows: list[dict[str, Any]],
    test_prediction: np.ndarray,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(SUMMARY_CSV, summary_rows)
    diagnostics[
        [
            "ID",
            "scenario_id",
            "layout_id",
            "scenario_time_idx",
            TARGET,
            "prediction",
            "residual_pred_minus_true",
            "residual_true_minus_pred",
            "abs_error",
            "target_band",
            "prediction_band",
        ]
    ].to_csv(OOF_CSV, index=False, encoding="utf-8")
    scenario_summary.to_csv(SCENARIO_CSV, index=False, encoding="utf-8")
    write_csv(TEST_SHIFT_CSV, test_shift_rows)

    overall = next(row for row in summary_rows if row["diagnostic_type"] == "overall")
    target_rows = [row for row in summary_rows if row["diagnostic_type"] == "target"]
    time_rows = [row for row in summary_rows if row["diagnostic_type"] == "time"]
    feature_rows = [row for row in summary_rows if row["diagnostic_type"] == "feature_quantile"]
    worst_feature_rows = sorted(
        feature_rows,
        key=lambda row: row["mae"],
        reverse=True,
    )[:15]
    worst_time_rows = sorted(
        time_rows,
        key=lambda row: row["mae"],
        reverse=True,
    )[:8]
    worst_target_rows = sorted(
        target_rows,
        key=lambda row: row["mae"],
        reverse=True,
    )
    high_bias_rows = sorted(
        summary_rows,
        key=lambda row: abs(row["bias_pred_minus_true"]),
        reverse=True,
    )[:20]

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": EXPERIMENT_NAME,
        "base_model": BASE_MODEL_NAME,
        "base_model_public": BASE_MODEL_PUBLIC,
        "base_model_scenario_mae": BASE_MODEL_SCENARIO_MAE,
        "base_model_layout_mae": BASE_MODEL_LAYOUT_MAE,
        "seeds": SEEDS,
        "environment": package_versions(),
        "folds": [asdict(result) for result in fold_results],
        "overall": overall,
        "target_band_rows": worst_target_rows,
        "worst_time_rows": worst_time_rows,
        "worst_feature_rows": worst_feature_rows,
        "largest_bias_rows": high_bias_rows,
        "test_prediction_quantiles": quantiles(test_prediction),
        "test_shift": test_shift_rows,
        "top_scenarios_by_mae": scenario_summary.head(30).to_dict(orient="records"),
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")

    lines = [
        "# EXP-010 Error Diagnostics Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        f"- base_model: `{BASE_MODEL_NAME}`",
        f"- base_public_score: `{BASE_MODEL_PUBLIC:.10f}`",
        f"- oof_mae: `{overall['mae']:.6f}`",
        f"- oof_bias_pred_minus_true: `{overall['bias_pred_minus_true']:.6f}`",
        f"- test_prediction_mean: `{payload['test_prediction_quantiles']['mean']:.6f}`",
        f"- test_prediction_p99: `{payload['test_prediction_quantiles']['p99']:.6f}`",
        "",
        "## Target Bands",
        "",
        "| band | rows | mae | bias | target_mean | pred_mean | abs_p95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in worst_target_rows:
        lines.append(
            "| "
            f"{row['group_value']} | "
            f"{row['rows']} | "
            f"{row['mae']:.6f} | "
            f"{row['bias_pred_minus_true']:.6f} | "
            f"{row['target_mean']:.6f} | "
            f"{row['prediction_mean']:.6f} | "
            f"{row['abs_error_p95']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Worst Time Slots",
            "",
            "| time_idx | rows | mae | bias | target_mean | pred_mean |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in worst_time_rows:
        lines.append(
            "| "
            f"{row['group_value']} | "
            f"{row['rows']} | "
            f"{row['mae']:.6f} | "
            f"{row['bias_pred_minus_true']:.6f} | "
            f"{row['target_mean']:.6f} | "
            f"{row['prediction_mean']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Worst Feature Bands",
            "",
            "| feature | band | rows | mae | bias | target_mean | pred_mean |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in worst_feature_rows:
        lines.append(
            "| "
            f"{row['group_name']} | "
            f"{row['group_value']} | "
            f"{row['rows']} | "
            f"{row['mae']:.6f} | "
            f"{row['bias_pred_minus_true']:.6f} | "
            f"{row['target_mean']:.6f} | "
            f"{row['prediction_mean']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Decision Notes",
            "",
            "- Use target-band and time-index diagnostics to decide whether tail modeling or time calibration should come next.",
            "- Use feature-band diagnostics to identify pressure regimes where residual correction may help.",
            "- This script does not change root `submission.csv`.",
        ]
    )

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("Loading data", flush=True)
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    layout = pd.read_csv(LAYOUT_PATH)
    operation_cols = operation_feature_columns(train)
    y = train[TARGET].to_numpy(dtype=float)

    print("Building EXP-009 core15 features", flush=True)
    x_train, feature_cols = build_features(train, layout, operation_cols)
    x_test, test_feature_cols = build_features(test, layout, operation_cols, feature_columns=feature_cols)
    if feature_cols != test_feature_cols:
        raise ValueError("Train/test feature columns are not aligned")
    print(f"Feature count: {len(feature_cols)}", flush=True)

    folds = group_kfold_indices(train["scenario_id"].astype(str).tolist(), N_SPLITS, RANDOM_STATE)
    seed_oofs: dict[int, np.ndarray] = {}
    seed_tests: dict[int, np.ndarray] = {}
    fold_results: list[FoldResult] = []

    for seed in SEEDS:
        print(f"Seed: {seed}", flush=True)
        oof_raw, test_raw, seed_fold_results = train_seed(
            y=y,
            features=x_train,
            test_features=x_test,
            folds=folds,
            seed=seed,
        )
        seed_oofs[seed] = oof_raw
        seed_tests[seed] = test_raw
        fold_results.extend(seed_fold_results)

    ensemble_oof = np.maximum(np.mean(list(seed_oofs.values()), axis=0), 0)
    ensemble_test = np.maximum(np.mean(list(seed_tests.values()), axis=0), 0)
    diagnostics = build_diagnostics_frame(train, layout, x_train, ensemble_oof)
    summary_rows = build_summary_rows(diagnostics)
    scenario_summary = build_scenario_summary(diagnostics)
    test_shift_rows = build_test_shift_rows(x_train, x_test, ensemble_oof, ensemble_test)
    write_outputs(fold_results, summary_rows, diagnostics, scenario_summary, test_shift_rows, ensemble_test)

    overall = next(row for row in summary_rows if row["diagnostic_type"] == "overall")
    print("", flush=True)
    print(f"OOF MAE: {overall['mae']:.6f}", flush=True)
    print(f"OOF bias pred-true: {overall['bias_pred_minus_true']:.6f}", flush=True)
    print(f"Wrote {SUMMARY_CSV.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {OOF_CSV.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SCENARIO_CSV.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {TEST_SHIFT_CSV.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
