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

from scripts.segment_wise_residual_scaling_experiment import (  # noqa: E402
    CURRENT_BEST_PUBLIC,
    EXP018_BOOSTER_CAP,
    EXP018_BETA,
    EXP018_BASE_CUTOFF,
    EXP018_PRESSURE_FEATURE,
    EXP018_PRESSURE_QUANTILE,
    EXP018_RESIDUAL_QUANTILE,
    EXP018_TIME_CUTOFF,
    EXP016_ALPHA,
    EXP016_CAP_NEG,
    EXP016_CAP_POS,
    RESIDUAL_SPEC,
    build_exp016_context,
    build_exp018_predictions,
    candidate_name,
    fit_thresholds,
    prediction_from_row,
)
from scripts.tail_aware_experiment import (  # noqa: E402
    FoldResult,
    build_features,
    metric_block,
    test_prediction_block,
)
from scripts.residual_stacking_experiment import (  # noqa: E402
    COMPACT_COLUMNS,
    EXP014_CAP,
    EXP014_SHRINKAGE,
    EXP014_SPEC_NAME,
    RESIDUAL_SEED,
    ResidualFoldResult,
)
from src.config import LAYOUT_PATH, SAMPLE_SUBMISSION_PATH, TARGET, TEST_PATH, TRAIN_PATH  # noqa: E402
from src.features import operation_feature_columns  # noqa: E402
from src.modeling import mae, package_versions  # noqa: E402
from src.paths import SUBMISSION_DIR  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
SUMMARY_CSV = REPORT_DIR / "risk_reduced_segment_scaling_summary.csv"
SUMMARY_JSON = REPORT_DIR / "risk_reduced_segment_scaling_summary.json"
SUMMARY_MD = REPORT_DIR / "risk_reduced_segment_scaling_summary.md"
SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp020_risk_reduced_segment_scaling.csv"
CURRENT_BEST_SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp019_segment_wise_residual_scaling.csv"

EXPERIMENT_NAME = "EXP-020"
CURRENT_BEST_MODEL = "EXP-019 segment-wise residual scaling"
EXP019_PUBLIC = 10.2056838241

EXP019_ROW: dict[str, Any] = {
    "base_alpha": 1.10,
    "low_cutoff": 25.0,
    "low_pos_alpha": 0.80,
    "negative_residual_quantile": 0.10,
    "negative_alpha": 1.25,
    "high_alpha": 1.65,
    "high_base_cutoff": 40.0,
    "pressure_feature": "pack_pressure",
    "pressure_quantile": 0.75,
    "high_residual_quantile": 0.90,
    "time_cutoff": 20,
    "cap_neg": 16.0,
    "cap_pos": 32.0,
    "use_exp018_booster": True,
}

BASE_ALPHAS = (1.10,)
LOW_CUTOFFS = (15.0, 20.0, 25.0)
LOW_POS_ALPHAS = (0.80, 0.90, 1.00)
NEGATIVE_RESIDUAL_QUANTILES = (0.05, 0.10)
NEGATIVE_ALPHAS = (1.10, 1.15, 1.20, 1.25)
HIGH_ALPHAS = (1.35, 1.45, 1.55, 1.65)
HIGH_BASE_CUTOFFS = (40.0, 45.0)
PRESSURE_FEATURES = ("pack_pressure",)
PRESSURE_QUANTILES = (0.75, 0.85)
HIGH_RESIDUAL_QUANTILES = (0.90,)
TIME_CUTOFFS = (20,)
CAP_PAIRS = ((12.0, 24.0), (16.0, 32.0))
USE_EXP018_BOOSTER = (False, True)
LAYOUT_CANDIDATE_LIMIT = 40


def fit_risk_thresholds(features: pd.DataFrame, residual_prediction: np.ndarray) -> dict[str, Any]:
    thresholds = fit_thresholds(features, residual_prediction)
    residual_quantiles = {
        EXP018_RESIDUAL_QUANTILE,
        *NEGATIVE_RESIDUAL_QUANTILES,
        *HIGH_RESIDUAL_QUANTILES,
    }
    for quantile in residual_quantiles:
        thresholds["residual"][quantile] = float(np.quantile(residual_prediction, quantile))

    pressure_features = {EXP018_PRESSURE_FEATURE, *PRESSURE_FEATURES}
    pressure_quantiles = {EXP018_PRESSURE_QUANTILE, *PRESSURE_QUANTILES}
    for feature in pressure_features:
        thresholds["pressure"].setdefault(feature, {})
        for quantile in pressure_quantiles:
            thresholds["pressure"][feature][quantile] = float(features[feature].quantile(quantile))
    return thresholds


def verify_current_best(test: pd.DataFrame, prediction: np.ndarray) -> None:
    if not CURRENT_BEST_SUBMISSION_PATH.exists():
        return
    submission = pd.read_csv(CURRENT_BEST_SUBMISSION_PATH)
    if not submission["ID"].equals(test["ID"]):
        raise ValueError("EXP-019 submission IDs do not match test IDs")
    current = submission[TARGET].to_numpy(dtype=float)
    max_diff = float(np.max(np.abs(current - prediction)))
    if max_diff > 1e-8:
        raise ValueError(f"Rebuilt EXP-019 test predictions drifted: max_diff={max_diff:.12f}")


def row_grid() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for base_alpha in BASE_ALPHAS:
        for low_cutoff in LOW_CUTOFFS:
            for low_pos_alpha in LOW_POS_ALPHAS:
                for negative_residual_quantile in NEGATIVE_RESIDUAL_QUANTILES:
                    for negative_alpha in NEGATIVE_ALPHAS:
                        for high_alpha in HIGH_ALPHAS:
                            for high_base_cutoff in HIGH_BASE_CUTOFFS:
                                for pressure_feature in PRESSURE_FEATURES:
                                    for pressure_quantile in PRESSURE_QUANTILES:
                                        for high_residual_quantile in HIGH_RESIDUAL_QUANTILES:
                                            for time_cutoff in TIME_CUTOFFS:
                                                for cap_neg, cap_pos in CAP_PAIRS:
                                                    for use_exp018_booster in USE_EXP018_BOOSTER:
                                                        rows.append(
                                                            {
                                                                "base_alpha": base_alpha,
                                                                "low_cutoff": low_cutoff,
                                                                "low_pos_alpha": low_pos_alpha,
                                                                "negative_residual_quantile": negative_residual_quantile,
                                                                "negative_alpha": negative_alpha,
                                                                "high_alpha": high_alpha,
                                                                "high_base_cutoff": high_base_cutoff,
                                                                "pressure_feature": pressure_feature,
                                                                "pressure_quantile": pressure_quantile,
                                                                "high_residual_quantile": high_residual_quantile,
                                                                "time_cutoff": time_cutoff,
                                                                "cap_neg": cap_neg,
                                                                "cap_pos": cap_pos,
                                                                "use_exp018_booster": use_exp018_booster,
                                                            }
                                                        )
    return rows


def summarize_candidate(
    y: np.ndarray,
    prediction: np.ndarray,
    exp018_prediction: np.ndarray,
    exp019_prediction: np.ndarray,
    test_prediction: np.ndarray,
    exp018_test_prediction: np.ndarray,
    exp019_test_prediction: np.ndarray,
    row: dict[str, Any],
    high_train_rate: float,
    high_test_rate: float,
    low_train_rate: float,
    negative_train_rate: float,
) -> dict[str, Any]:
    metrics_vs_exp019 = metric_block(y, prediction, exp019_prediction)
    test_vs_exp019 = test_prediction_block(test_prediction, exp019_test_prediction)
    correction_vs_exp019 = prediction - exp019_prediction
    test_correction_vs_exp019 = test_prediction - exp019_test_prediction
    test_correction_vs_exp018 = test_prediction - exp018_test_prediction

    payload = {
        **row,
        "candidate": candidate_name(row),
        "high_train_rate": high_train_rate,
        "high_test_rate": high_test_rate,
        "low_train_rate": low_train_rate,
        "negative_train_rate": negative_train_rate,
        "test_changed_rate_vs_exp019": float(np.mean(np.abs(test_correction_vs_exp019) > 1e-10)),
        "test_changed_rate_vs_exp018": float(np.mean(np.abs(test_correction_vs_exp018) > 1e-10)),
        "scenario_mae": metrics_vs_exp019["mae"],
        "scenario_delta_vs_exp019": metrics_vs_exp019["mae"] - mae(y, exp019_prediction),
        "scenario_delta_vs_exp018": metrics_vs_exp019["mae"] - mae(y, exp018_prediction),
        "scenario_tail50_delta_vs_exp019": metrics_vs_exp019["tail50_delta"],
        "scenario_low5_delta_vs_exp019": metrics_vs_exp019["low5_delta"],
        "scenario_correction_mean_vs_exp019": float(np.mean(correction_vs_exp019)),
        "scenario_correction_p95_vs_exp019": float(np.quantile(correction_vs_exp019, 0.95)),
        "scenario_correction_p99_vs_exp019": float(np.quantile(correction_vs_exp019, 0.99)),
        "layout_mae": None,
        "layout_delta_vs_exp019": None,
        "layout_delta_vs_exp018": None,
        "layout_tail50_delta_vs_exp019": None,
        "layout_low5_delta_vs_exp019": None,
        **test_vs_exp019,
        "test_correction_mean_vs_exp019": float(np.mean(test_correction_vs_exp019)),
        "test_correction_p95_vs_exp019": float(np.quantile(test_correction_vs_exp019, 0.95)),
        "test_correction_p99_vs_exp019": float(np.quantile(test_correction_vs_exp019, 0.99)),
        "test_correction_mean_vs_exp018": float(np.mean(test_correction_vs_exp018)),
        "test_correction_p95_vs_exp018": float(np.quantile(test_correction_vs_exp018, 0.95)),
        "test_correction_p99_vs_exp018": float(np.quantile(test_correction_vs_exp018, 0.99)),
        "write_submission_candidate": False,
    }
    return payload


def build_candidate_rows(
    y: np.ndarray,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    exp014_oof: np.ndarray,
    exp014_test: np.ndarray,
    exp016_oof: np.ndarray,
    exp016_test: np.ndarray,
    exp018_oof: np.ndarray,
    exp018_test: np.ndarray,
    exp019_oof: np.ndarray,
    exp019_test: np.ndarray,
    residual_oof: np.ndarray,
    residual_test: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    thresholds = fit_risk_thresholds(x_train, residual_oof)

    for row in row_grid():
        prediction, high_mask, low_mask, negative_mask = prediction_from_row(
            row=row,
            features=x_train,
            exp014_prediction=exp014_oof,
            exp016_prediction=exp016_oof,
            exp018_prediction=exp018_oof,
            residual_prediction=residual_oof,
            thresholds=thresholds,
        )
        test_prediction, test_high_mask, _, _ = prediction_from_row(
            row=row,
            features=x_test,
            exp014_prediction=exp014_test,
            exp016_prediction=exp016_test,
            exp018_prediction=exp018_test,
            residual_prediction=residual_test,
            thresholds=thresholds,
        )
        rows.append(
            summarize_candidate(
                y=y,
                prediction=prediction,
                exp018_prediction=exp018_oof,
                exp019_prediction=exp019_oof,
                test_prediction=test_prediction,
                exp018_test_prediction=exp018_test,
                exp019_test_prediction=exp019_test,
                row=row,
                high_train_rate=float(high_mask.mean()),
                high_test_rate=float(test_high_mask.mean()),
                low_train_rate=float(low_mask.mean()),
                negative_train_rate=float(negative_mask.mean()),
            )
        )
    return rows


def select_for_layout(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    strict = [
        row
        for row in rows
        if row["scenario_delta_vs_exp018"] <= -0.0006
        and row["scenario_delta_vs_exp019"] <= 0.00075
        and row["test_max"] <= 94.0
        and row["test_changed_rate_vs_exp018"] <= 0.25
        and row["scenario_low5_delta_vs_exp019"] <= 0.02
    ]
    candidates = strict
    if not candidates:
        candidates = [
            row
            for row in rows
            if row["scenario_delta_vs_exp018"] <= -0.0006
            and row["scenario_delta_vs_exp019"] <= 0.00075
            and (row["test_max"] <= 94.0 or row["test_changed_rate_vs_exp018"] <= 0.25)
            and row["scenario_low5_delta_vs_exp019"] <= 0.02
        ]
    candidates.sort(
        key=lambda row: (
            row["scenario_delta_vs_exp019"],
            row["test_max"],
            row["test_changed_rate_vs_exp018"],
            row["test_p99"],
        )
    )
    return candidates[:LAYOUT_CANDIDATE_LIMIT]


def attach_layout_metrics(
    rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    y: np.ndarray,
    x_train: pd.DataFrame,
    exp014_layout: np.ndarray,
    exp016_layout: np.ndarray,
    exp018_layout: np.ndarray,
    exp019_layout: np.ndarray,
    layout_residual_oof: np.ndarray,
) -> None:
    row_by_name = {row["candidate"]: row for row in rows}
    thresholds = fit_risk_thresholds(x_train, layout_residual_oof)
    exp018_layout_mae = mae(y, exp018_layout)
    exp019_layout_mae = mae(y, exp019_layout)

    for row in selected_rows:
        prediction, _, _, _ = prediction_from_row(
            row=row,
            features=x_train,
            exp014_prediction=exp014_layout,
            exp016_prediction=exp016_layout,
            exp018_prediction=exp018_layout,
            residual_prediction=layout_residual_oof,
            thresholds=thresholds,
        )
        metrics = metric_block(y, prediction, exp019_layout)
        target_row = row_by_name[row["candidate"]]
        target_row["layout_mae"] = metrics["mae"]
        target_row["layout_delta_vs_exp019"] = metrics["mae"] - exp019_layout_mae
        target_row["layout_delta_vs_exp018"] = metrics["mae"] - exp018_layout_mae
        target_row["layout_tail50_delta_vs_exp019"] = metrics["tail50_delta"]
        target_row["layout_low5_delta_vs_exp019"] = metrics["low5_delta"]


def choose_candidate(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        row
        for row in rows
        if row["layout_delta_vs_exp019"] is not None
        and row["scenario_delta_vs_exp018"] <= -0.0006
        and row["scenario_delta_vs_exp019"] <= 0.00075
        and row["layout_delta_vs_exp019"] <= 0.001
        and row["test_max"] <= 94.0
        and row["test_changed_rate_vs_exp018"] <= 0.25
        and row["scenario_low5_delta_vs_exp019"] <= 0.02
    ]
    if not candidates:
        return None
    candidates.sort(
        key=lambda row: (
            row["scenario_delta_vs_exp019"],
            row["test_max"],
            row["test_changed_rate_vs_exp018"],
            row["layout_delta_vs_exp019"],
        )
    )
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
    fold_results: list[FoldResult | ResidualFoldResult],
    selected_rows: list[dict[str, Any]],
    chosen_candidate: dict[str, Any] | None,
    wrote_submission: bool,
    exp018_scenario_mae: float,
    exp019_scenario_mae: float,
    exp018_layout_mae: float,
    exp019_layout_mae: float,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": EXPERIMENT_NAME,
        "current_best_model": CURRENT_BEST_MODEL,
        "current_best_public": EXP019_PUBLIC,
        "previous_public": CURRENT_BEST_PUBLIC,
        "exp018_scenario_mae": exp018_scenario_mae,
        "exp019_scenario_mae": exp019_scenario_mae,
        "exp018_layout_mae": exp018_layout_mae,
        "exp019_layout_mae": exp019_layout_mae,
        "exp016_alpha": EXP016_ALPHA,
        "exp016_cap_neg": EXP016_CAP_NEG,
        "exp016_cap_pos": EXP016_CAP_POS,
        "exp018_booster": {
            "residual_quantile": EXP018_RESIDUAL_QUANTILE,
            "base_cutoff": EXP018_BASE_CUTOFF,
            "pressure_feature": EXP018_PRESSURE_FEATURE,
            "pressure_quantile": EXP018_PRESSURE_QUANTILE,
            "time_cutoff": EXP018_TIME_CUTOFF,
            "beta": EXP018_BETA,
            "cap": EXP018_BOOSTER_CAP,
        },
        "exp019_candidate": EXP019_ROW,
        "exp014_spec_name": EXP014_SPEC_NAME,
        "exp014_shrinkage": EXP014_SHRINKAGE,
        "exp014_cap": EXP014_CAP,
        "residual_seed": RESIDUAL_SEED,
        "compact_columns": COMPACT_COLUMNS,
        "residual_spec": asdict(RESIDUAL_SPEC),
        "candidate_space": {
            "base_alphas": BASE_ALPHAS,
            "low_cutoffs": LOW_CUTOFFS,
            "low_pos_alphas": LOW_POS_ALPHAS,
            "negative_residual_quantiles": NEGATIVE_RESIDUAL_QUANTILES,
            "negative_alphas": NEGATIVE_ALPHAS,
            "high_alphas": HIGH_ALPHAS,
            "high_base_cutoffs": HIGH_BASE_CUTOFFS,
            "pressure_features": PRESSURE_FEATURES,
            "pressure_quantiles": PRESSURE_QUANTILES,
            "high_residual_quantiles": HIGH_RESIDUAL_QUANTILES,
            "time_cutoffs": TIME_CUTOFFS,
            "cap_pairs": CAP_PAIRS,
            "use_exp018_booster": USE_EXP018_BOOSTER,
        },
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

    top_rows = sorted(rows, key=lambda row: row["scenario_delta_vs_exp019"])[:25]
    layout_rows = sorted(
        [row for row in rows if row["layout_delta_vs_exp019"] is not None],
        key=lambda row: row["scenario_delta_vs_exp019"],
    )
    lines = [
        "# EXP-020 Risk-Reduced Segment Scaling Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        f"- current_best_model: `{CURRENT_BEST_MODEL}`",
        f"- current_best_public: `{EXP019_PUBLIC:.10f}`",
        f"- exp018_scenario_mae: `{exp018_scenario_mae:.6f}`",
        f"- exp019_scenario_mae: `{exp019_scenario_mae:.6f}`",
        f"- exp018_layout_mae: `{exp018_layout_mae:.6f}`",
        f"- exp019_layout_mae: `{exp019_layout_mae:.6f}`",
        f"- chosen_candidate: `{chosen_candidate['candidate'] if chosen_candidate else None}`",
        f"- wrote_submission: `{wrote_submission}`",
        "- wrote_root_submission: `False`",
        "",
        "## Top Scenario Candidates",
        "",
        "| candidate | delta_vs_exp019 | delta_vs_exp018 | layout_delta_vs_exp019 | changed_vs_exp018 | changed_vs_exp019 | test_p99 | test_max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in top_rows:
        layout_delta = row["layout_delta_vs_exp019"]
        layout_delta_text = f"{layout_delta:.6f}" if layout_delta is not None else ""
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_delta_vs_exp019']:.6f} | "
            f"{row['scenario_delta_vs_exp018']:.6f} | "
            f"{layout_delta_text} | "
            f"{row['test_changed_rate_vs_exp018']:.6f} | "
            f"{row['test_changed_rate_vs_exp019']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Layout-Stressed Candidates",
            "",
            "| candidate | delta_vs_exp019 | layout_delta_vs_exp019 | changed_vs_exp018 | test_p99 | test_max |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in layout_rows:
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_delta_vs_exp019']:.6f} | "
            f"{row['layout_delta_vs_exp019']:.6f} | "
            f"{row['test_changed_rate_vs_exp018']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} |"
        )

    lines.extend(["", "## Decision Notes", ""])
    if chosen_candidate:
        lines.append("- A risk-reduced segment scaling candidate passed the local/layout/risk gate and was written as an EXP-020 submission candidate.")
    else:
        lines.append("- No risk-reduced candidate passed the local/layout/risk gate. Keep EXP-019 as the active submission.")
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
    print("Rebuilding EXP-016 context", flush=True)
    (
        exp014_oof,
        exp014_test,
        exp014_layout,
        exp016_oof,
        exp016_test,
        exp016_layout,
        residual_oof,
        residual_test,
        layout_residual_oof,
        rebuild_folds,
    ) = build_exp016_context(
        y=y,
        train=train,
        test=test,
        x_train=x_train,
        x_test=x_test,
        fold_results=fold_results,
    )
    fold_results.extend(rebuild_folds)

    print("Rebuilding EXP-018 baseline", flush=True)
    exp018_oof, exp018_test, exp018_layout = build_exp018_predictions(
        x_train=x_train,
        x_test=x_test,
        exp016_oof=exp016_oof,
        exp016_test=exp016_test,
        exp016_layout=exp016_layout,
        residual_oof=residual_oof,
        residual_test=residual_test,
        layout_residual_oof=layout_residual_oof,
    )

    print("Rebuilding EXP-019 current best", flush=True)
    thresholds = fit_risk_thresholds(x_train, residual_oof)
    exp019_oof, _, _, _ = prediction_from_row(
        row=EXP019_ROW,
        features=x_train,
        exp014_prediction=exp014_oof,
        exp016_prediction=exp016_oof,
        exp018_prediction=exp018_oof,
        residual_prediction=residual_oof,
        thresholds=thresholds,
    )
    exp019_test, _, _, _ = prediction_from_row(
        row=EXP019_ROW,
        features=x_test,
        exp014_prediction=exp014_test,
        exp016_prediction=exp016_test,
        exp018_prediction=exp018_test,
        residual_prediction=residual_test,
        thresholds=thresholds,
    )
    layout_thresholds = fit_risk_thresholds(x_train, layout_residual_oof)
    exp019_layout, _, _, _ = prediction_from_row(
        row=EXP019_ROW,
        features=x_train,
        exp014_prediction=exp014_layout,
        exp016_prediction=exp016_layout,
        exp018_prediction=exp018_layout,
        residual_prediction=layout_residual_oof,
        thresholds=layout_thresholds,
    )
    verify_current_best(test, exp019_test)

    exp018_scenario_mae = mae(y, exp018_oof)
    exp019_scenario_mae = mae(y, exp019_oof)
    exp018_layout_mae = mae(y, exp018_layout)
    exp019_layout_mae = mae(y, exp019_layout)
    print(f"EXP-018 scenario MAE rebuilt: {exp018_scenario_mae:.6f}", flush=True)
    print(f"EXP-019 scenario MAE rebuilt: {exp019_scenario_mae:.6f}", flush=True)
    print(f"EXP-018 layout stress rebuilt: {exp018_layout_mae:.6f}", flush=True)
    print(f"EXP-019 layout stress rebuilt: {exp019_layout_mae:.6f}", flush=True)

    print("Building risk-reduced candidates", flush=True)
    rows = build_candidate_rows(
        y=y,
        x_train=x_train,
        x_test=x_test,
        exp014_oof=exp014_oof,
        exp014_test=exp014_test,
        exp016_oof=exp016_oof,
        exp016_test=exp016_test,
        exp018_oof=exp018_oof,
        exp018_test=exp018_test,
        exp019_oof=exp019_oof,
        exp019_test=exp019_test,
        residual_oof=residual_oof,
        residual_test=residual_test,
    )
    print(f"Candidate count: {len(rows)}", flush=True)

    selected_rows = select_for_layout(rows)
    print(
        "Selected for layout stress: "
        + ", ".join(row["candidate"] for row in selected_rows),
        flush=True,
    )
    attach_layout_metrics(
        rows=rows,
        selected_rows=selected_rows,
        y=y,
        x_train=x_train,
        exp014_layout=exp014_layout,
        exp016_layout=exp016_layout,
        exp018_layout=exp018_layout,
        exp019_layout=exp019_layout,
        layout_residual_oof=layout_residual_oof,
    )

    chosen_candidate = choose_candidate(rows)
    wrote_submission = chosen_candidate is not None
    if chosen_candidate:
        chosen_candidate["write_submission_candidate"] = True
        test_prediction, _, _, _ = prediction_from_row(
            row=chosen_candidate,
            features=x_test,
            exp014_prediction=exp014_test,
            exp016_prediction=exp016_test,
            exp018_prediction=exp018_test,
            residual_prediction=residual_test,
            thresholds=thresholds,
        )
        write_submission(test=test, sample_submission=sample_submission, prediction=test_prediction)

    write_outputs(
        rows=rows,
        fold_results=fold_results,
        selected_rows=selected_rows,
        chosen_candidate=chosen_candidate,
        wrote_submission=wrote_submission,
        exp018_scenario_mae=exp018_scenario_mae,
        exp019_scenario_mae=exp019_scenario_mae,
        exp018_layout_mae=exp018_layout_mae,
        exp019_layout_mae=exp019_layout_mae,
    )

    best_scenario = min(rows, key=lambda row: row["scenario_delta_vs_exp019"])
    print("", flush=True)
    print(f"Current best EXP-019 scenario MAE: {exp019_scenario_mae:.6f}", flush=True)
    print(
        f"Best scenario candidate: {best_scenario['candidate']} "
        f"delta_vs_exp019={best_scenario['scenario_delta_vs_exp019']:.6f}, "
        f"delta_vs_exp018={best_scenario['scenario_delta_vs_exp018']:.6f}",
        flush=True,
    )
    if chosen_candidate:
        print(
            f"Submission candidate: {chosen_candidate['candidate']} "
            f"delta_vs_exp019={chosen_candidate['scenario_delta_vs_exp019']:.6f}, "
            f"layout_delta_vs_exp019={chosen_candidate['layout_delta_vs_exp019']:.6f}, "
            f"changed_vs_exp018={chosen_candidate['test_changed_rate_vs_exp018']:.6f}, "
            f"test_max={chosen_candidate['test_max']:.6f}",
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
