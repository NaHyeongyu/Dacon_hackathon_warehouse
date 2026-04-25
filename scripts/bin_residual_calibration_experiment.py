from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.tail_aware_experiment import (  # noqa: E402
    BASE_MODEL_NAME,
    BASE_SCENARIO_MAE,
    FoldResult,
    build_features,
    build_layout_folds,
    build_scenario_folds,
    load_base_oof,
    load_base_test,
    metric_block,
    test_prediction_block,
    train_base_single_seed,
    train_tail_classifiers,
    train_tail_regressors,
)
from src.config import LAYOUT_PATH, SAMPLE_SUBMISSION_PATH, TARGET, TEST_PATH, TRAIN_PATH  # noqa: E402
from src.features import operation_feature_columns  # noqa: E402
from src.modeling import mae, package_versions  # noqa: E402
from src.paths import SUBMISSION_DIR  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
SUMMARY_CSV = REPORT_DIR / "bin_residual_calibration_summary.csv"
SUMMARY_JSON = REPORT_DIR / "bin_residual_calibration_summary.json"
SUMMARY_MD = REPORT_DIR / "bin_residual_calibration_summary.md"
SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp014_bin_residual_calibration.csv"
ROOT_SUBMISSION_PATH = PROJECT_ROOT / "submission.csv"

EXPERIMENT_NAME = "EXP-014"
CURRENT_BEST_MODEL = "EXP-012 selective tail gate"
CURRENT_BEST_PUBLIC = 10.2338212757
CURRENT_BEST_SCENARIO_MAE = 8.779961
CURRENT_BEST_LAYOUT_STRESS_MAE = 8.815674
CURRENT_BEST_SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp012_selective_tail_gate.csv"

EXP012_THRESHOLD = 45.0
EXP012_OBJECTIVE = "regression_l1"
EXP012_PROBABILITY_CUTOFF = 0.35
EXP012_BASE_CUTOFF = 25.0
EXP012_PRESSURE_FEATURE = "orders_per_pack_station"
EXP012_PRESSURE_QUANTILE = 0.90
EXP012_ALPHA = 0.10

PREDICTION_BIN_EDGES = (-np.inf, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, np.inf)
TIME_GROUP_EDGES = (-1, 7, 15, 24)
PRESSURE_QUANTILES = (0.50, 0.75, 0.90, 0.95)
SPEC_NAMES = (
    "pred",
    "pred_time",
    "pred_time_exact",
    "pred_orders",
    "pred_orders_time",
    "pred_pack_pressure",
    "pred_pack_pressure_time",
)
SHRINKAGES = (0.25, 0.50, 0.75, 1.00)
CAPS = (0.50, 1.00, 2.00, 3.00)
MIN_COUNT = 500


def load_current_best_test(test: pd.DataFrame) -> np.ndarray:
    if not CURRENT_BEST_SUBMISSION_PATH.exists():
        raise FileNotFoundError(f"Missing {CURRENT_BEST_SUBMISSION_PATH.relative_to(PROJECT_ROOT)}")
    submission = pd.read_csv(CURRENT_BEST_SUBMISSION_PATH)
    if not submission["ID"].equals(test["ID"]):
        raise ValueError("EXP-012 submission IDs do not match test IDs")
    return submission[TARGET].to_numpy(dtype=float)


def exp012_gate_mask(
    features: pd.DataFrame,
    base_prediction: np.ndarray,
    probability: np.ndarray,
    pressure_threshold: float,
) -> np.ndarray:
    return (
        (probability >= EXP012_PROBABILITY_CUTOFF)
        & (base_prediction >= EXP012_BASE_CUTOFF)
        & (features[EXP012_PRESSURE_FEATURE].to_numpy(dtype=float) >= pressure_threshold)
    )


def apply_exp012_correction(
    features: pd.DataFrame,
    base_prediction: np.ndarray,
    probability: np.ndarray,
    tail_prediction: np.ndarray,
    pressure_threshold: float,
) -> np.ndarray:
    mask = exp012_gate_mask(
        features=features,
        base_prediction=base_prediction,
        probability=probability,
        pressure_threshold=pressure_threshold,
    )
    correction = EXP012_ALPHA * mask.astype(float) * np.maximum(0, tail_prediction - base_prediction)
    return np.maximum(base_prediction + correction, 0)


def build_exp012_predictions(
    y: np.ndarray,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    fold_results: list[FoldResult],
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    base_oof = np.maximum(load_base_oof(train), 0)
    base_test = np.maximum(load_base_test(test), 0)
    scenario_folds = build_scenario_folds(train)
    classifiers = train_tail_classifiers(
        y=y,
        features=x_train,
        test_features=x_test,
        folds=scenario_folds,
        thresholds=(EXP012_THRESHOLD,),
        split_name="scenario_group_kfold_exp012_rebuild",
        fold_results=fold_results,
    )
    regressors = train_tail_regressors(
        y=y,
        features=x_train,
        test_features=x_test,
        folds=scenario_folds,
        pairs=((EXP012_THRESHOLD, EXP012_OBJECTIVE),),
        split_name="scenario_group_kfold_exp012_rebuild",
        fold_results=fold_results,
    )
    pressure_threshold = float(x_train[EXP012_PRESSURE_FEATURE].quantile(EXP012_PRESSURE_QUANTILE))
    exp012_oof = apply_exp012_correction(
        features=x_train,
        base_prediction=base_oof,
        probability=classifiers[EXP012_THRESHOLD].oof,
        tail_prediction=regressors[(EXP012_THRESHOLD, EXP012_OBJECTIVE)].oof,
        pressure_threshold=pressure_threshold,
    )
    exp012_test = apply_exp012_correction(
        features=x_test,
        base_prediction=base_test,
        probability=classifiers[EXP012_THRESHOLD].test,
        tail_prediction=regressors[(EXP012_THRESHOLD, EXP012_OBJECTIVE)].test,
        pressure_threshold=pressure_threshold,
    )
    metadata = {
        "pressure_threshold": pressure_threshold,
        "scenario_selected_rate": float(
            exp012_gate_mask(x_train, base_oof, classifiers[EXP012_THRESHOLD].oof, pressure_threshold).mean()
        ),
        "test_selected_rate": float(
            exp012_gate_mask(x_test, base_test, classifiers[EXP012_THRESHOLD].test, pressure_threshold).mean()
        ),
    }
    return exp012_oof, exp012_test, metadata


def build_exp012_layout_prediction(
    y: np.ndarray,
    x_train: pd.DataFrame,
    train: pd.DataFrame,
    fold_results: list[FoldResult],
) -> np.ndarray:
    layout_folds = build_layout_folds(train)
    base_layout = train_base_single_seed(
        y=y,
        features=x_train,
        folds=layout_folds,
        split_name="layout_group_holdout_exp012_rebuild",
        fold_results=fold_results,
    )
    classifiers = train_tail_classifiers(
        y=y,
        features=x_train,
        test_features=None,
        folds=layout_folds,
        thresholds=(EXP012_THRESHOLD,),
        split_name="layout_group_holdout_exp012_rebuild",
        fold_results=fold_results,
    )
    regressors = train_tail_regressors(
        y=y,
        features=x_train,
        test_features=None,
        folds=layout_folds,
        pairs=((EXP012_THRESHOLD, EXP012_OBJECTIVE),),
        split_name="layout_group_holdout_exp012_rebuild",
        fold_results=fold_results,
    )
    pressure_threshold = float(x_train[EXP012_PRESSURE_FEATURE].quantile(EXP012_PRESSURE_QUANTILE))
    return apply_exp012_correction(
        features=x_train,
        base_prediction=base_layout,
        probability=classifiers[EXP012_THRESHOLD].oof,
        tail_prediction=regressors[(EXP012_THRESHOLD, EXP012_OBJECTIVE)].oof,
        pressure_threshold=pressure_threshold,
    )


def pressure_edges(features: pd.DataFrame, feature: str) -> list[float]:
    quantile_values = [
        float(features[feature].quantile(q))
        for q in PRESSURE_QUANTILES
    ]
    unique_values = sorted(set(quantile_values))
    return [-np.inf, *unique_values, np.inf]


def key_frame(
    features: pd.DataFrame,
    prediction: np.ndarray,
    spec_name: str,
    pressure_thresholds: dict[str, list[float]],
) -> pd.DataFrame:
    frame = pd.DataFrame(index=features.index)
    frame["pred_bin"] = pd.cut(
        pd.Series(prediction, index=features.index),
        bins=PREDICTION_BIN_EDGES,
        labels=False,
        include_lowest=True,
    ).fillna(-1).astype("int16")

    if "time" in spec_name:
        if "time_exact" in spec_name:
            frame["time_bin"] = features["scenario_time_idx"].astype("int16")
        else:
            frame["time_bin"] = pd.cut(
                features["scenario_time_idx"],
                bins=TIME_GROUP_EDGES,
                labels=False,
                include_lowest=True,
            ).fillna(-1).astype("int16")

    if "orders" in spec_name:
        frame["pressure_bin"] = pd.cut(
            features["orders_per_pack_station"],
            bins=pressure_thresholds["orders_per_pack_station"],
            labels=False,
            include_lowest=True,
        ).fillna(-1).astype("int16")
    elif "pack_pressure" in spec_name:
        frame["pressure_bin"] = pd.cut(
            features["pack_pressure"],
            bins=pressure_thresholds["pack_pressure"],
            labels=False,
            include_lowest=True,
        ).fillna(-1).astype("int16")

    return frame


def fit_group_corrections(
    y: np.ndarray,
    prediction: np.ndarray,
    keys: pd.DataFrame,
    train_indices: np.ndarray,
) -> pd.DataFrame:
    fit_data = keys.iloc[train_indices].copy()
    fit_data["residual"] = y[train_indices] - prediction[train_indices]
    grouped = fit_data.groupby(list(keys.columns), observed=True)["residual"].agg(["median", "count"]).reset_index()
    grouped = grouped[grouped["count"] >= MIN_COUNT].copy()
    return grouped


def apply_group_corrections(
    prediction: np.ndarray,
    keys: pd.DataFrame,
    corrections: pd.DataFrame,
    target_indices: np.ndarray,
    shrinkage: float,
    cap: float,
) -> np.ndarray:
    target_keys = keys.iloc[target_indices].copy()
    target_keys["_position"] = np.arange(len(target_indices))
    merged = target_keys.merge(corrections, on=list(keys.columns), how="left")
    correction_values = merged["median"].fillna(0.0).to_numpy(dtype=float)
    correction_values = np.clip(correction_values, -cap, cap)

    calibrated = prediction.copy()
    calibrated[target_indices] = np.maximum(
        prediction[target_indices] + shrinkage * correction_values,
        0,
    )
    return calibrated


def calibrated_oof(
    y: np.ndarray,
    prediction: np.ndarray,
    features: pd.DataFrame,
    folds: list[list[int]],
    spec_name: str,
    shrinkage: float,
    cap: float,
    pressure_thresholds: dict[str, list[float]],
) -> np.ndarray:
    keys = key_frame(features, prediction, spec_name, pressure_thresholds)
    calibrated = prediction.copy()
    all_indices = np.arange(len(y))
    for valid_indices_list in folds:
        valid_indices = np.array(valid_indices_list, dtype=int)
        train_indices = np.setdiff1d(all_indices, valid_indices, assume_unique=False)
        corrections = fit_group_corrections(
            y=y,
            prediction=prediction,
            keys=keys,
            train_indices=train_indices,
        )
        calibrated = apply_group_corrections(
            prediction=calibrated,
            keys=keys,
            corrections=corrections,
            target_indices=valid_indices,
            shrinkage=shrinkage,
            cap=cap,
        )
    return calibrated


def calibrated_test(
    y: np.ndarray,
    train_prediction: np.ndarray,
    test_prediction: np.ndarray,
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    spec_name: str,
    shrinkage: float,
    cap: float,
    pressure_thresholds: dict[str, list[float]],
) -> np.ndarray:
    train_keys = key_frame(train_features, train_prediction, spec_name, pressure_thresholds)
    test_keys = key_frame(test_features, test_prediction, spec_name, pressure_thresholds)
    corrections = fit_group_corrections(
        y=y,
        prediction=train_prediction,
        keys=train_keys,
        train_indices=np.arange(len(y)),
    )
    target_indices = np.arange(len(test_prediction))
    return apply_group_corrections(
        prediction=test_prediction,
        keys=test_keys,
        corrections=corrections,
        target_indices=target_indices,
        shrinkage=shrinkage,
        cap=cap,
    )


def summarize_candidate(
    y: np.ndarray,
    prediction: np.ndarray,
    base_prediction: np.ndarray,
    test_prediction: np.ndarray,
    base_test_prediction: np.ndarray,
    candidate: str,
    spec_name: str,
    shrinkage: float,
    cap: float,
) -> dict[str, Any]:
    metrics = metric_block(y, prediction, base_prediction)
    test_metrics = test_prediction_block(test_prediction, base_test_prediction)
    correction = prediction - base_prediction
    test_correction = test_prediction - base_test_prediction
    return {
        "candidate": candidate,
        "spec_name": spec_name,
        "shrinkage": shrinkage,
        "cap": cap,
        "scenario_mae": metrics["mae"],
        "scenario_delta_vs_exp012": metrics["mae"] - CURRENT_BEST_SCENARIO_MAE,
        "scenario_tail50_delta": metrics["tail50_delta"],
        "scenario_low5_delta": metrics["low5_delta"],
        "scenario_correction_mean": float(np.mean(correction)),
        "scenario_correction_p95": float(np.quantile(correction, 0.95)),
        "scenario_correction_p99": float(np.quantile(correction, 0.99)),
        "layout_mae": None,
        "layout_delta_vs_exp012": None,
        "layout_tail50_delta": None,
        "layout_low5_delta": None,
        **test_metrics,
        "test_correction_mean": float(np.mean(test_correction)),
        "test_correction_p95": float(np.quantile(test_correction, 0.95)),
        "test_correction_p99": float(np.quantile(test_correction, 0.99)),
        "write_submission_candidate": False,
    }


def build_candidate_rows(
    y: np.ndarray,
    scenario_prediction: np.ndarray,
    test_prediction: np.ndarray,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    scenario_folds: list[list[int]],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    rows: list[dict[str, Any]] = []
    test_predictions: dict[str, np.ndarray] = {}
    pressure_thresholds = {
        "orders_per_pack_station": pressure_edges(x_train, "orders_per_pack_station"),
        "pack_pressure": pressure_edges(x_train, "pack_pressure"),
    }
    base_test_metrics = test_prediction_block(test_prediction, test_prediction)
    base_metrics = metric_block(y, scenario_prediction, scenario_prediction)
    rows.append(
        {
            "candidate": "exp012_base",
            "spec_name": "base",
            "shrinkage": 0.0,
            "cap": 0.0,
            "scenario_mae": base_metrics["mae"],
            "scenario_delta_vs_exp012": 0.0,
            "scenario_tail50_delta": 0.0,
            "scenario_low5_delta": 0.0,
            "scenario_correction_mean": 0.0,
            "scenario_correction_p95": 0.0,
            "scenario_correction_p99": 0.0,
            "layout_mae": None,
            "layout_delta_vs_exp012": None,
            "layout_tail50_delta": None,
            "layout_low5_delta": None,
            **base_test_metrics,
            "test_correction_mean": 0.0,
            "test_correction_p95": 0.0,
            "test_correction_p99": 0.0,
            "write_submission_candidate": False,
        }
    )

    for spec_name in SPEC_NAMES:
        for shrinkage in SHRINKAGES:
            for cap in CAPS:
                candidate = f"{spec_name}_s{shrinkage:.2f}_cap{cap:.1f}"
                prediction = calibrated_oof(
                    y=y,
                    prediction=scenario_prediction,
                    features=x_train,
                    folds=scenario_folds,
                    spec_name=spec_name,
                    shrinkage=shrinkage,
                    cap=cap,
                    pressure_thresholds=pressure_thresholds,
                )
                candidate_test = calibrated_test(
                    y=y,
                    train_prediction=scenario_prediction,
                    test_prediction=test_prediction,
                    train_features=x_train,
                    test_features=x_test,
                    spec_name=spec_name,
                    shrinkage=shrinkage,
                    cap=cap,
                    pressure_thresholds=pressure_thresholds,
                )
                rows.append(
                    summarize_candidate(
                        y=y,
                        prediction=prediction,
                        base_prediction=scenario_prediction,
                        test_prediction=candidate_test,
                        base_test_prediction=test_prediction,
                        candidate=candidate,
                        spec_name=spec_name,
                        shrinkage=shrinkage,
                        cap=cap,
                    )
                )
                test_predictions[candidate] = candidate_test
    return rows, test_predictions


def select_for_layout(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in rows
        if row["candidate"] != "exp012_base"
        and row["scenario_delta_vs_exp012"] < -0.001
        and abs(row["test_correction_mean"]) <= 1.0
        and abs(row["test_correction_p99"]) <= 3.5
        and row["test_p99"] <= 55.0
        and row["test_max"] <= 80.0
    ]
    if not candidates:
        candidates = [
            row
            for row in rows
            if row["candidate"] != "exp012_base"
            and row["test_p99"] <= 55.0
            and row["test_max"] <= 80.0
        ]
    candidates.sort(key=lambda row: (row["scenario_mae"], row["test_p99"], abs(row["test_correction_mean"])))
    return candidates[:12]


def attach_layout_metrics(
    rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    y: np.ndarray,
    layout_prediction: np.ndarray,
    x_train: pd.DataFrame,
    layout_folds: list[list[int]],
) -> None:
    pressure_thresholds = {
        "orders_per_pack_station": pressure_edges(x_train, "orders_per_pack_station"),
        "pack_pressure": pressure_edges(x_train, "pack_pressure"),
    }
    row_by_name = {row["candidate"]: row for row in rows}
    base_metrics = metric_block(y, layout_prediction, layout_prediction)
    row_by_name["exp012_base"]["layout_mae"] = base_metrics["mae"]
    row_by_name["exp012_base"]["layout_delta_vs_exp012"] = 0.0
    row_by_name["exp012_base"]["layout_tail50_delta"] = 0.0
    row_by_name["exp012_base"]["layout_low5_delta"] = 0.0

    for row in selected_rows:
        prediction = calibrated_oof(
            y=y,
            prediction=layout_prediction,
            features=x_train,
            folds=layout_folds,
            spec_name=str(row["spec_name"]),
            shrinkage=float(row["shrinkage"]),
            cap=float(row["cap"]),
            pressure_thresholds=pressure_thresholds,
        )
        metrics = metric_block(y, prediction, layout_prediction)
        target_row = row_by_name[row["candidate"]]
        target_row["layout_mae"] = metrics["mae"]
        target_row["layout_delta_vs_exp012"] = metrics["mae"] - CURRENT_BEST_LAYOUT_STRESS_MAE
        target_row["layout_tail50_delta"] = metrics["tail50_delta"]
        target_row["layout_low5_delta"] = metrics["low5_delta"]


def choose_candidate(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        row
        for row in rows
        if row["candidate"] != "exp012_base"
        and row["layout_delta_vs_exp012"] is not None
        and row["scenario_delta_vs_exp012"] < -0.002
        and row["layout_delta_vs_exp012"] <= 0.0
        and row["test_p99"] <= 55.0
        and row["test_max"] <= 80.0
        and abs(row["test_correction_mean"]) <= 1.0
        and row["scenario_low5_delta"] <= 0.05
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
    fold_results: list[FoldResult],
    selected_rows: list[dict[str, Any]],
    chosen_candidate: dict[str, Any] | None,
    wrote_submission: bool,
    exp012_metadata: dict[str, float],
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": EXPERIMENT_NAME,
        "base_model": BASE_MODEL_NAME,
        "current_best_model": CURRENT_BEST_MODEL,
        "current_best_public": CURRENT_BEST_PUBLIC,
        "current_best_scenario_mae": CURRENT_BEST_SCENARIO_MAE,
        "current_best_layout_stress_mae": CURRENT_BEST_LAYOUT_STRESS_MAE,
        "prediction_bin_edges": PREDICTION_BIN_EDGES,
        "spec_names": SPEC_NAMES,
        "shrinkages": SHRINKAGES,
        "caps": CAPS,
        "min_count": MIN_COUNT,
        "exp012_metadata": exp012_metadata,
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
        [row for row in rows if row["candidate"] != "exp012_base"],
        key=lambda row: row["scenario_mae"],
    )[:20]
    layout_rows = sorted(
        [row for row in rows if row["candidate"] != "exp012_base" and row["layout_delta_vs_exp012"] is not None],
        key=lambda row: row["scenario_mae"],
    )

    lines = [
        "# EXP-014 Bin Residual Calibration Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        f"- current_best_model: `{CURRENT_BEST_MODEL}`",
        f"- current_best_public: `{CURRENT_BEST_PUBLIC:.10f}`",
        f"- chosen_candidate: `{chosen_candidate['candidate'] if chosen_candidate else None}`",
        f"- wrote_submission: `{wrote_submission}`",
        "- wrote_root_submission: `False`",
        "",
        "## Top Scenario Candidates",
        "",
        "| candidate | scenario_mae | delta_vs_exp012 | low5_delta | test_mean_corr | test_p99_corr | test_p99 | layout_delta_vs_exp012 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in top_rows:
        layout_delta = row["layout_delta_vs_exp012"]
        layout_delta_text = f"{layout_delta:.6f}" if layout_delta is not None else ""
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_mae']:.6f} | "
            f"{row['scenario_delta_vs_exp012']:.6f} | "
            f"{row['scenario_low5_delta']:.6f} | "
            f"{row['test_correction_mean']:.6f} | "
            f"{row['test_correction_p99']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{layout_delta_text} |"
        )

    lines.extend(
        [
            "",
            "## Layout-Stressed Candidates",
            "",
            "| candidate | scenario_delta_vs_exp012 | layout_delta_vs_exp012 | low5_delta | test_p99 | test_max |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in layout_rows:
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_delta_vs_exp012']:.6f} | "
            f"{row['layout_delta_vs_exp012']:.6f} | "
            f"{row['scenario_low5_delta']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} |"
        )

    lines.extend(["", "## Decision Notes", ""])
    if chosen_candidate:
        lines.append("- A calibrated candidate passed the local/layout gate and was written as an EXP-014 submission candidate.")
    else:
        lines.append("- No calibrated candidate passed the local/layout gate. Keep EXP-012 as the active submission.")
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

    fold_results: list[FoldResult] = []
    scenario_folds = build_scenario_folds(train)
    layout_folds = build_layout_folds(train)

    print("Rebuilding EXP-012 scenario predictions", flush=True)
    exp012_oof, exp012_test, exp012_metadata = build_exp012_predictions(
        y=y,
        x_train=x_train,
        x_test=x_test,
        train=train,
        test=test,
        fold_results=fold_results,
    )
    current_best_test = load_current_best_test(test)
    if not np.allclose(exp012_test, current_best_test):
        max_diff = float(np.max(np.abs(exp012_test - current_best_test)))
        raise ValueError(f"Rebuilt EXP-012 test predictions drifted: max_diff={max_diff:.12f}")

    print("Building calibration candidates", flush=True)
    rows, test_predictions = build_candidate_rows(
        y=y,
        scenario_prediction=exp012_oof,
        test_prediction=exp012_test,
        x_train=x_train,
        x_test=x_test,
        scenario_folds=scenario_folds,
    )
    selected_rows = select_for_layout(rows)
    print(
        "Selected for layout stress: "
        + ", ".join(row["candidate"] for row in selected_rows),
        flush=True,
    )

    print("Rebuilding EXP-012 layout prediction", flush=True)
    exp012_layout = build_exp012_layout_prediction(
        y=y,
        x_train=x_train,
        train=train,
        fold_results=fold_results,
    )
    attach_layout_metrics(
        rows=rows,
        selected_rows=selected_rows,
        y=y,
        layout_prediction=exp012_layout,
        x_train=x_train,
        layout_folds=layout_folds,
    )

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
        exp012_metadata=exp012_metadata,
    )

    best_scenario = min(
        [row for row in rows if row["candidate"] != "exp012_base"],
        key=lambda row: row["scenario_mae"],
    )
    print("", flush=True)
    print(f"EXP-012 scenario MAE: {mae(y, exp012_oof):.6f}", flush=True)
    print(
        f"Best scenario candidate: {best_scenario['candidate']} "
        f"mae={best_scenario['scenario_mae']:.6f}, "
        f"delta_vs_exp012={best_scenario['scenario_delta_vs_exp012']:.6f}",
        flush=True,
    )
    if chosen_candidate:
        print(
            f"Submission candidate: {chosen_candidate['candidate']} "
            f"scenario_delta_vs_exp012={chosen_candidate['scenario_delta_vs_exp012']:.6f}, "
            f"layout_delta_vs_exp012={chosen_candidate['layout_delta_vs_exp012']:.6f}",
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
