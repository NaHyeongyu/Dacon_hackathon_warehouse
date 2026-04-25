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

from scripts.bin_residual_calibration_experiment import (  # noqa: E402
    build_exp012_layout_prediction,
    build_exp012_predictions,
    calibrated_oof,
    calibrated_test,
    pressure_edges,
)
from scripts.tail_aware_experiment import (  # noqa: E402
    FoldResult,
    build_features,
    build_layout_folds,
    build_scenario_folds,
    metric_block,
    test_prediction_block,
)
from src.config import LAYOUT_PATH, SAMPLE_SUBMISSION_PATH, TARGET, TEST_PATH, TRAIN_PATH  # noqa: E402
from src.features import operation_feature_columns  # noqa: E402
from src.modeling import LGBM_BASELINE_PARAMS, mae, package_versions  # noqa: E402
from src.paths import SUBMISSION_DIR  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
SUMMARY_CSV = REPORT_DIR / "residual_stacking_summary.csv"
SUMMARY_JSON = REPORT_DIR / "residual_stacking_summary.json"
SUMMARY_MD = REPORT_DIR / "residual_stacking_summary.md"
SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp015_residual_stacking.csv"
ROOT_SUBMISSION_PATH = PROJECT_ROOT / "submission.csv"
EXP014_SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp014_bin_residual_calibration.csv"

EXPERIMENT_NAME = "EXP-015"
BASE_MODEL = "EXP-014 bin residual calibration"
CURRENT_BEST_PUBLIC_MODEL = "EXP-012 selective tail gate"
CURRENT_BEST_PUBLIC = 10.2338212757
EXP014_SCENARIO_MAE = 8.773926
EXP014_LAYOUT_STRESS_MAE = 8.810715

EXP014_SPEC_NAME = "pred_orders_time"
EXP014_SHRINKAGE = 0.75
EXP014_CAP = 3.0

RESIDUAL_SEED = 2026
ALPHAS = (0.10, 0.20, 0.30, 0.50, 0.75, 1.00)
CAP_PAIRS = ((2.0, 4.0), (3.0, 6.0), (5.0, 10.0), (8.0, 16.0))
LAYOUT_CANDIDATE_LIMIT = 12

COMPACT_COLUMNS = (
    "scenario_time_idx",
    "scenario_time_progress",
    "scenario_time_remaining",
    "order_inflow_15m",
    "unique_sku_15m",
    "avg_items_per_order",
    "urgent_order_ratio",
    "heavy_item_ratio",
    "robot_active",
    "robot_idle",
    "robot_charging",
    "robot_utilization",
    "low_battery_ratio",
    "charge_queue_length",
    "avg_charge_wait",
    "congestion_score",
    "max_zone_density",
    "blocked_path_15m",
    "near_collision_15m",
    "fault_count_15m",
    "avg_recovery_time",
    "pack_utilization",
    "loading_dock_util",
    "staff_on_floor",
    "label_print_queue",
    "wms_response_time_ms",
    "scanner_error_rate",
    "network_latency_ms",
    "intersection_wait_time_avg",
    "outbound_truck_wait_min",
    "backorder_ratio",
    "orders_per_active_robot",
    "orders_per_pack_station",
    "charge_queue_per_charger",
    "charging_robot_ratio",
    "active_robot_ratio",
    "congestion_trip",
    "battery_pressure",
    "dock_pressure",
    "pack_pressure",
    "urgent_congestion_pressure",
    "blocked_intersection_pressure",
)


@dataclass(frozen=True)
class ResidualSpec:
    name: str
    feature_set: str
    objective: str
    num_leaves: int
    min_child_samples: int
    learning_rate: float
    n_estimators: int
    alpha: float | None = None


@dataclass(frozen=True)
class ResidualFoldResult:
    split: str
    spec: str
    fold: int
    train_rows: int
    valid_rows: int
    feature_count: int
    best_iteration: int
    residual_mae: float
    residual_pred_mean: float
    residual_pred_p95: float
    residual_pred_p99: float


RESIDUAL_SPECS = (
    ResidualSpec(
        name="compact_l1",
        feature_set="compact",
        objective="regression_l1",
        num_leaves=31,
        min_child_samples=120,
        learning_rate=0.04,
        n_estimators=450,
    ),
    ResidualSpec(
        name="compact_l2",
        feature_set="compact",
        objective="regression",
        num_leaves=31,
        min_child_samples=120,
        learning_rate=0.04,
        n_estimators=450,
    ),
    ResidualSpec(
        name="compact_q60",
        feature_set="compact",
        objective="quantile",
        alpha=0.60,
        num_leaves=31,
        min_child_samples=120,
        learning_rate=0.04,
        n_estimators=450,
    ),
    ResidualSpec(
        name="full_l1",
        feature_set="full",
        objective="regression_l1",
        num_leaves=31,
        min_child_samples=220,
        learning_rate=0.035,
        n_estimators=450,
    ),
    ResidualSpec(
        name="full_l2",
        feature_set="full",
        objective="regression",
        num_leaves=31,
        min_child_samples=220,
        learning_rate=0.035,
        n_estimators=450,
    ),
)


def quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
        "p05": float(np.quantile(values, 0.05)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
    }


def residual_params(spec: ResidualSpec) -> dict[str, Any]:
    params = dict(LGBM_BASELINE_PARAMS)
    params.update(
        {
            "objective": spec.objective,
            "metric": "mae",
            "learning_rate": spec.learning_rate,
            "n_estimators": spec.n_estimators,
            "num_leaves": spec.num_leaves,
            "min_child_samples": spec.min_child_samples,
            "reg_alpha": 0.25,
            "reg_lambda": 0.25,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "random_state": RESIDUAL_SEED,
            "bagging_seed": RESIDUAL_SEED,
            "feature_fraction_seed": RESIDUAL_SEED,
            "data_random_seed": RESIDUAL_SEED,
        }
    )
    if spec.objective == "quantile":
        params["alpha"] = spec.alpha
    return params


def add_prediction_meta(features: pd.DataFrame, base_prediction: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame(index=features.index)
    base = pd.Series(base_prediction, index=features.index, name="base_pred")
    frame["base_pred"] = base
    frame["base_pred_log1p"] = np.log1p(np.maximum(base, 0))
    frame["base_pred_sq"] = base * base
    frame["base_pred_bin"] = pd.cut(
        base,
        bins=(-np.inf, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, np.inf),
        labels=False,
        include_lowest=True,
    ).fillna(-1).astype("int16")

    for column in (
        "scenario_time_progress",
        "orders_per_pack_station",
        "pack_pressure",
        "dock_pressure",
        "battery_pressure",
        "congestion_score",
        "loading_dock_util",
        "pack_utilization",
    ):
        if column in features.columns:
            values = features[column]
            frame[f"base_pred_x_{column}"] = base * values

    return frame


def build_meta_features(
    features: pd.DataFrame,
    base_prediction: np.ndarray,
    feature_set: str,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    if feature_set == "compact":
        selected = [column for column in COMPACT_COLUMNS if column in features.columns]
        frame = features[selected].copy()
    elif feature_set == "full":
        frame = features.copy()
    else:
        raise ValueError(f"Unsupported feature_set: {feature_set}")

    frame = pd.concat(
        [frame.reset_index(drop=True), add_prediction_meta(features, base_prediction).reset_index(drop=True)],
        axis=1,
    )
    frame = frame.replace([np.inf, -np.inf], np.nan)

    if feature_columns is not None:
        for column in feature_columns:
            if column not in frame.columns:
                frame[column] = 0
        frame = frame[feature_columns]

    return frame, list(frame.columns)


def train_residual_model(
    residual_target: np.ndarray,
    train_meta: pd.DataFrame,
    folds: list[list[int]],
    spec: ResidualSpec,
    split_name: str,
    test_meta: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None, list[ResidualFoldResult]]:
    all_indices = np.arange(len(residual_target))
    oof = np.zeros(len(residual_target), dtype=float)
    test_prediction = np.zeros(len(test_meta), dtype=float) if test_meta is not None else None
    fold_results: list[ResidualFoldResult] = []
    params = residual_params(spec)

    for fold, valid_indices_list in enumerate(folds, start=1):
        valid_indices = np.array(valid_indices_list, dtype=int)
        train_indices = np.setdiff1d(all_indices, valid_indices, assume_unique=False)

        model = LGBMRegressor(**params)
        model.fit(
            train_meta.iloc[train_indices],
            residual_target[train_indices],
            eval_set=[(train_meta.iloc[valid_indices], residual_target[valid_indices])],
            eval_metric="mae",
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )

        valid_prediction = model.predict(train_meta.iloc[valid_indices], num_iteration=model.best_iteration_)
        oof[valid_indices] = valid_prediction
        if test_meta is not None and test_prediction is not None:
            test_prediction += model.predict(test_meta, num_iteration=model.best_iteration_) / len(folds)

        q = quantiles(valid_prediction)
        fold_result = ResidualFoldResult(
            split=split_name,
            spec=spec.name,
            fold=fold,
            train_rows=len(train_indices),
            valid_rows=len(valid_indices),
            feature_count=train_meta.shape[1],
            best_iteration=int(model.best_iteration_ or params["n_estimators"]),
            residual_mae=mae(residual_target[valid_indices], valid_prediction),
            residual_pred_mean=q["mean"],
            residual_pred_p95=q["p95"],
            residual_pred_p99=q["p99"],
        )
        fold_results.append(fold_result)
        print(
            f"{split_name} | {spec.name} | fold {fold}: "
            f"residual_mae={fold_result.residual_mae:.6f}, "
            f"best_iter={fold_result.best_iteration}",
            flush=True,
        )

    return oof, test_prediction, fold_results


def apply_residual_correction(
    base_prediction: np.ndarray,
    residual_prediction: np.ndarray,
    alpha: float,
    cap_neg: float,
    cap_pos: float,
) -> np.ndarray:
    correction = alpha * np.clip(residual_prediction, -cap_neg, cap_pos)
    return np.maximum(base_prediction + correction, 0)


def row_for_candidate(
    y: np.ndarray,
    prediction: np.ndarray,
    base_prediction: np.ndarray,
    test_prediction: np.ndarray,
    base_test_prediction: np.ndarray,
    spec: ResidualSpec,
    alpha: float,
    cap_neg: float,
    cap_pos: float,
) -> dict[str, Any]:
    metrics = metric_block(y, prediction, base_prediction)
    test_metrics = test_prediction_block(test_prediction, base_test_prediction)
    correction = prediction - base_prediction
    test_correction = test_prediction - base_test_prediction
    return {
        "candidate": f"{spec.name}_a{alpha:.2f}_cap{cap_neg:.0f}_{cap_pos:.0f}",
        "spec": spec.name,
        "feature_set": spec.feature_set,
        "objective": spec.objective if spec.objective != "quantile" else f"quantile_{spec.alpha:.2f}",
        "alpha": alpha,
        "cap_neg": cap_neg,
        "cap_pos": cap_pos,
        "scenario_mae": metrics["mae"],
        "scenario_delta_vs_exp014": metrics["mae"] - mae(y, base_prediction),
        "scenario_tail50_delta": metrics["tail50_delta"],
        "scenario_low5_delta": metrics["low5_delta"],
        "scenario_correction_mean": float(np.mean(correction)),
        "scenario_correction_p95": float(np.quantile(correction, 0.95)),
        "scenario_correction_p99": float(np.quantile(correction, 0.99)),
        "layout_mae": None,
        "layout_delta_vs_exp014": None,
        "layout_tail50_delta": None,
        "layout_low5_delta": None,
        **test_metrics,
        "test_correction_mean": float(np.mean(test_correction)),
        "test_correction_p95": float(np.quantile(test_correction, 0.95)),
        "test_correction_p99": float(np.quantile(test_correction, 0.99)),
        "write_submission_candidate": False,
    }


def build_exp014_predictions(
    y: np.ndarray,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    fold_results: list[FoldResult],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scenario_folds = build_scenario_folds(train)
    layout_folds = build_layout_folds(train)
    exp012_oof, exp012_test, _ = build_exp012_predictions(
        y=y,
        x_train=x_train,
        x_test=x_test,
        train=train,
        test=test,
        fold_results=fold_results,
    )
    exp012_layout = build_exp012_layout_prediction(
        y=y,
        x_train=x_train,
        train=train,
        fold_results=fold_results,
    )
    pressure_thresholds = {
        "orders_per_pack_station": pressure_edges(x_train, "orders_per_pack_station"),
        "pack_pressure": pressure_edges(x_train, "pack_pressure"),
    }
    exp014_oof = calibrated_oof(
        y=y,
        prediction=exp012_oof,
        features=x_train,
        folds=scenario_folds,
        spec_name=EXP014_SPEC_NAME,
        shrinkage=EXP014_SHRINKAGE,
        cap=EXP014_CAP,
        pressure_thresholds=pressure_thresholds,
    )
    exp014_test = calibrated_test(
        y=y,
        train_prediction=exp012_oof,
        test_prediction=exp012_test,
        train_features=x_train,
        test_features=x_test,
        spec_name=EXP014_SPEC_NAME,
        shrinkage=EXP014_SHRINKAGE,
        cap=EXP014_CAP,
        pressure_thresholds=pressure_thresholds,
    )
    exp014_layout = calibrated_oof(
        y=y,
        prediction=exp012_layout,
        features=x_train,
        folds=layout_folds,
        spec_name=EXP014_SPEC_NAME,
        shrinkage=EXP014_SHRINKAGE,
        cap=EXP014_CAP,
        pressure_thresholds=pressure_thresholds,
    )
    return exp014_oof, exp014_test, exp014_layout


def build_candidate_rows(
    y: np.ndarray,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    train: pd.DataFrame,
    base_prediction: np.ndarray,
    base_test_prediction: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, np.ndarray], list[ResidualFoldResult]]:
    scenario_folds = build_scenario_folds(train)
    residual_target = y - base_prediction
    rows: list[dict[str, Any]] = []
    test_predictions: dict[str, np.ndarray] = {}
    residual_predictions: dict[str, np.ndarray] = {}
    fold_results: list[ResidualFoldResult] = []

    base_metrics = metric_block(y, base_prediction, base_prediction)
    base_test_metrics = test_prediction_block(base_test_prediction, base_test_prediction)
    rows.append(
        {
            "candidate": "exp014_base",
            "spec": "base",
            "feature_set": "base",
            "objective": "base",
            "alpha": 0.0,
            "cap_neg": 0.0,
            "cap_pos": 0.0,
            "scenario_mae": base_metrics["mae"],
            "scenario_delta_vs_exp014": 0.0,
            "scenario_tail50_delta": 0.0,
            "scenario_low5_delta": 0.0,
            "scenario_correction_mean": 0.0,
            "scenario_correction_p95": 0.0,
            "scenario_correction_p99": 0.0,
            "layout_mae": None,
            "layout_delta_vs_exp014": None,
            "layout_tail50_delta": None,
            "layout_low5_delta": None,
            **base_test_metrics,
            "test_correction_mean": 0.0,
            "test_correction_p95": 0.0,
            "test_correction_p99": 0.0,
            "write_submission_candidate": False,
        }
    )

    for spec in RESIDUAL_SPECS:
        print(f"Training scenario residual model: {spec.name}", flush=True)
        train_meta, meta_cols = build_meta_features(x_train, base_prediction, spec.feature_set)
        test_meta, test_cols = build_meta_features(x_test, base_test_prediction, spec.feature_set, feature_columns=meta_cols)
        if meta_cols != test_cols:
            raise ValueError(f"Meta columns are not aligned for {spec.name}")
        residual_oof, residual_test, spec_fold_results = train_residual_model(
            residual_target=residual_target,
            train_meta=train_meta,
            folds=scenario_folds,
            spec=spec,
            split_name="scenario_group_kfold",
            test_meta=test_meta,
        )
        if residual_test is None:
            raise ValueError("Scenario residual model did not produce test predictions")
        fold_results.extend(spec_fold_results)
        residual_predictions[spec.name] = residual_oof

        for alpha in ALPHAS:
            for cap_neg, cap_pos in CAP_PAIRS:
                prediction = apply_residual_correction(
                    base_prediction=base_prediction,
                    residual_prediction=residual_oof,
                    alpha=alpha,
                    cap_neg=cap_neg,
                    cap_pos=cap_pos,
                )
                test_prediction = apply_residual_correction(
                    base_prediction=base_test_prediction,
                    residual_prediction=residual_test,
                    alpha=alpha,
                    cap_neg=cap_neg,
                    cap_pos=cap_pos,
                )
                row = row_for_candidate(
                    y=y,
                    prediction=prediction,
                    base_prediction=base_prediction,
                    test_prediction=test_prediction,
                    base_test_prediction=base_test_prediction,
                    spec=spec,
                    alpha=alpha,
                    cap_neg=cap_neg,
                    cap_pos=cap_pos,
                )
                rows.append(row)
                test_predictions[row["candidate"]] = test_prediction

    return rows, test_predictions, residual_predictions, fold_results


def select_for_layout(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in rows
        if row["candidate"] != "exp014_base"
        and row["scenario_delta_vs_exp014"] < -0.003
        and row["test_p99"] <= 56.0
        and row["test_max"] <= 85.0
        and abs(row["test_correction_mean"]) <= 1.5
        and row["scenario_low5_delta"] <= 0.10
    ]
    if not candidates:
        candidates = [
            row
            for row in rows
            if row["candidate"] != "exp014_base"
            and row["test_p99"] <= 56.0
            and row["test_max"] <= 85.0
        ]
    candidates.sort(key=lambda row: (row["scenario_mae"], row["test_p99"], abs(row["test_correction_mean"])))
    return candidates[:LAYOUT_CANDIDATE_LIMIT]


def attach_layout_metrics(
    rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    y: np.ndarray,
    x_train: pd.DataFrame,
    train: pd.DataFrame,
    base_layout_prediction: np.ndarray,
) -> list[ResidualFoldResult]:
    layout_folds = build_layout_folds(train)
    row_by_name = {row["candidate"]: row for row in rows}
    base_metrics = metric_block(y, base_layout_prediction, base_layout_prediction)
    row_by_name["exp014_base"]["layout_mae"] = base_metrics["mae"]
    row_by_name["exp014_base"]["layout_delta_vs_exp014"] = 0.0
    row_by_name["exp014_base"]["layout_tail50_delta"] = 0.0
    row_by_name["exp014_base"]["layout_low5_delta"] = 0.0

    fold_results: list[ResidualFoldResult] = []
    selected_specs = {row["spec"] for row in selected_rows}
    spec_by_name = {spec.name: spec for spec in RESIDUAL_SPECS}
    layout_residual_predictions: dict[str, np.ndarray] = {}

    for spec_name in selected_specs:
        spec = spec_by_name[spec_name]
        print(f"Training layout residual model: {spec.name}", flush=True)
        layout_meta, _ = build_meta_features(x_train, base_layout_prediction, spec.feature_set)
        residual_target = y - base_layout_prediction
        residual_oof, _, spec_fold_results = train_residual_model(
            residual_target=residual_target,
            train_meta=layout_meta,
            folds=layout_folds,
            spec=spec,
            split_name="layout_group_holdout",
            test_meta=None,
        )
        fold_results.extend(spec_fold_results)
        layout_residual_predictions[spec_name] = residual_oof

    for row in selected_rows:
        residual_oof = layout_residual_predictions[str(row["spec"])]
        prediction = apply_residual_correction(
            base_prediction=base_layout_prediction,
            residual_prediction=residual_oof,
            alpha=float(row["alpha"]),
            cap_neg=float(row["cap_neg"]),
            cap_pos=float(row["cap_pos"]),
        )
        metrics = metric_block(y, prediction, base_layout_prediction)
        target_row = row_by_name[row["candidate"]]
        target_row["layout_mae"] = metrics["mae"]
        target_row["layout_delta_vs_exp014"] = metrics["mae"] - base_metrics["mae"]
        target_row["layout_tail50_delta"] = metrics["tail50_delta"]
        target_row["layout_low5_delta"] = metrics["low5_delta"]

    return fold_results


def choose_candidate(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        row
        for row in rows
        if row["candidate"] != "exp014_base"
        and row["layout_delta_vs_exp014"] is not None
        and row["scenario_delta_vs_exp014"] <= -0.005
        and row["layout_delta_vs_exp014"] <= 0.0
        and row["scenario_low5_delta"] <= 0.05
        and row["test_p99"] <= 56.0
        and row["test_max"] <= 85.0
        and abs(row["test_correction_mean"]) <= 1.2
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda row: (row["scenario_mae"], row["layout_mae"], row["test_p99"]))
    return candidates[0]


def write_submission(test: pd.DataFrame, sample_submission: pd.DataFrame, prediction: np.ndarray) -> None:
    if not sample_submission["ID"].equals(test["ID"]):
        raise ValueError("sample_submission IDs do not match test IDs")
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    submission = sample_submission.copy()
    submission[TARGET] = np.maximum(prediction, 0)
    submission.to_csv(SUBMISSION_PATH, index=False, encoding="utf-8")


def write_outputs(
    rows: list[dict[str, Any]],
    fold_results: list[ResidualFoldResult | FoldResult],
    selected_rows: list[dict[str, Any]],
    chosen_candidate: dict[str, Any] | None,
    wrote_submission: bool,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": EXPERIMENT_NAME,
        "base_model": BASE_MODEL,
        "current_best_public_model": CURRENT_BEST_PUBLIC_MODEL,
        "current_best_public": CURRENT_BEST_PUBLIC,
        "exp014_scenario_mae_reference": EXP014_SCENARIO_MAE,
        "exp014_layout_stress_mae_reference": EXP014_LAYOUT_STRESS_MAE,
        "residual_specs": [asdict(spec) for spec in RESIDUAL_SPECS],
        "alphas": ALPHAS,
        "cap_pairs": CAP_PAIRS,
        "selected_layout_candidates": [row["candidate"] for row in selected_rows],
        "chosen_candidate": chosen_candidate,
        "wrote_submission": wrote_submission,
        "submission_path": str(SUBMISSION_PATH.relative_to(PROJECT_ROOT)) if wrote_submission else None,
        "wrote_root_submission": False,
        "environment": package_versions(),
        "summary": rows,
        "folds": [asdict(result) for result in fold_results],
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")

    top_rows = sorted(
        [row for row in rows if row["candidate"] != "exp014_base"],
        key=lambda row: row["scenario_mae"],
    )[:20]
    layout_rows = sorted(
        [row for row in rows if row["candidate"] != "exp014_base" and row["layout_delta_vs_exp014"] is not None],
        key=lambda row: row["scenario_mae"],
    )

    lines = [
        "# EXP-015 Residual Stacking Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        f"- base_model: `{BASE_MODEL}`",
        f"- current_best_public_model: `{CURRENT_BEST_PUBLIC_MODEL}`",
        f"- current_best_public: `{CURRENT_BEST_PUBLIC:.10f}`",
        f"- chosen_candidate: `{chosen_candidate['candidate'] if chosen_candidate else None}`",
        f"- wrote_submission: `{wrote_submission}`",
        "- wrote_root_submission: `False`",
        "",
        "## Top Scenario Candidates",
        "",
        "| candidate | scenario_mae | delta_vs_exp014 | low5_delta | test_mean_corr | test_p99_corr | test_p99 | test_max | layout_delta_vs_exp014 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in top_rows:
        layout_delta = row["layout_delta_vs_exp014"]
        layout_delta_text = f"{layout_delta:.6f}" if layout_delta is not None else ""
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_mae']:.6f} | "
            f"{row['scenario_delta_vs_exp014']:.6f} | "
            f"{row['scenario_low5_delta']:.6f} | "
            f"{row['test_correction_mean']:.6f} | "
            f"{row['test_correction_p99']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} | "
            f"{layout_delta_text} |"
        )

    lines.extend(
        [
            "",
            "## Layout-Stressed Candidates",
            "",
            "| candidate | scenario_delta_vs_exp014 | layout_delta_vs_exp014 | low5_delta | test_p99 | test_max |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in layout_rows:
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_delta_vs_exp014']:.6f} | "
            f"{row['layout_delta_vs_exp014']:.6f} | "
            f"{row['scenario_low5_delta']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} |"
        )

    lines.extend(["", "## Decision Notes", ""])
    if chosen_candidate:
        lines.append("- A residual stacking candidate passed the local/layout gate and was written as an EXP-015 submission candidate.")
    else:
        lines.append("- No residual stacking candidate passed the local/layout gate. Keep the active submission unchanged.")
    lines.append("- Root `submission.csv` is not overwritten by this script.")

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("Loading data", flush=True)
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    layout = pd.read_csv(LAYOUT_PATH)
    sample_submission = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    y = train[TARGET].to_numpy(dtype=float)

    print("Building EXP-009 core15 features", flush=True)
    operation_cols = operation_feature_columns(train)
    x_train, feature_cols = build_features(train, layout, operation_cols)
    x_test, test_feature_cols = build_features(test, layout, operation_cols, feature_columns=feature_cols)
    if feature_cols != test_feature_cols:
        raise ValueError("Train/test feature columns are not aligned")
    print(f"Feature count: {len(feature_cols)}", flush=True)

    fold_results: list[FoldResult | ResidualFoldResult] = []

    print("Rebuilding EXP-014 base predictions", flush=True)
    exp014_oof, exp014_test, exp014_layout = build_exp014_predictions(
        y=y,
        x_train=x_train,
        x_test=x_test,
        train=train,
        test=test,
        fold_results=fold_results,  # type: ignore[arg-type]
    )
    if EXP014_SUBMISSION_PATH.exists():
        exp014_submission = pd.read_csv(EXP014_SUBMISSION_PATH)
        if not exp014_submission["ID"].equals(test["ID"]):
            raise ValueError("EXP-014 submission IDs do not match test IDs")
        max_diff = float(np.max(np.abs(exp014_submission[TARGET].to_numpy(dtype=float) - exp014_test)))
        if max_diff > 1e-8:
            raise ValueError(f"Rebuilt EXP-014 test predictions drifted: max_diff={max_diff:.12f}")

    print(f"EXP-014 scenario MAE rebuilt: {mae(y, exp014_oof):.6f}", flush=True)
    print(f"EXP-014 layout stress rebuilt: {mae(y, exp014_layout):.6f}", flush=True)

    rows, test_predictions, _, residual_fold_results = build_candidate_rows(
        y=y,
        x_train=x_train,
        x_test=x_test,
        train=train,
        base_prediction=exp014_oof,
        base_test_prediction=exp014_test,
    )
    fold_results.extend(residual_fold_results)

    selected_rows = select_for_layout(rows)
    print(
        "Selected for layout stress: "
        + ", ".join(row["candidate"] for row in selected_rows),
        flush=True,
    )
    layout_fold_results = attach_layout_metrics(
        rows=rows,
        selected_rows=selected_rows,
        y=y,
        x_train=x_train,
        train=train,
        base_layout_prediction=exp014_layout,
    )
    fold_results.extend(layout_fold_results)

    chosen_candidate = choose_candidate(rows)
    wrote_submission = chosen_candidate is not None
    if chosen_candidate:
        chosen_candidate["write_submission_candidate"] = True
        write_submission(
            test=test,
            sample_submission=sample_submission,
            prediction=test_predictions[chosen_candidate["candidate"]],
        )

    write_outputs(
        rows=rows,
        fold_results=fold_results,
        selected_rows=selected_rows,
        chosen_candidate=chosen_candidate,
        wrote_submission=wrote_submission,
    )

    best_scenario = min(
        [row for row in rows if row["candidate"] != "exp014_base"],
        key=lambda row: row["scenario_mae"],
    )
    print("", flush=True)
    print(f"Base EXP-014 scenario MAE: {mae(y, exp014_oof):.6f}", flush=True)
    print(
        f"Best scenario candidate: {best_scenario['candidate']} "
        f"mae={best_scenario['scenario_mae']:.6f}, "
        f"delta={best_scenario['scenario_delta_vs_exp014']:.6f}",
        flush=True,
    )
    if chosen_candidate:
        print(
            f"Submission candidate: {chosen_candidate['candidate']} "
            f"scenario_delta={chosen_candidate['scenario_delta_vs_exp014']:.6f}, "
            f"layout_delta={chosen_candidate['layout_delta_vs_exp014']:.6f}",
            flush=True,
        )
        print(f"Wrote {SUBMISSION_PATH.relative_to(PROJECT_ROOT)}", flush=True)
    else:
        print("No candidate passed the submission gate", flush=True)
    print(f"Wrote {SUMMARY_CSV.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
