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

from scripts.residual_stacking_experiment import (  # noqa: E402
    COMPACT_COLUMNS,
    EXP014_SUBMISSION_PATH,
    EXP014_SPEC_NAME,
    EXP014_SHRINKAGE,
    EXP014_CAP,
    RESIDUAL_SEED,
    ResidualFoldResult,
    ResidualSpec,
    build_exp014_predictions,
    build_meta_features,
    train_residual_model,
)
from scripts.selective_aggressive_residual_booster_experiment import apply_booster  # noqa: E402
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
from src.modeling import mae, package_versions  # noqa: E402
from src.paths import SUBMISSION_DIR  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
SUMMARY_CSV = REPORT_DIR / "segment_wise_residual_scaling_summary.csv"
SUMMARY_JSON = REPORT_DIR / "segment_wise_residual_scaling_summary.json"
SUMMARY_MD = REPORT_DIR / "segment_wise_residual_scaling_summary.md"
SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp019_segment_wise_residual_scaling.csv"
CURRENT_BEST_SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp018_selective_aggressive_residual_booster.csv"

EXPERIMENT_NAME = "EXP-019"
CURRENT_BEST_MODEL = "EXP-018 selective aggressive residual booster"
CURRENT_BEST_PUBLIC = 10.2060559807
EXP016_ALPHA = 1.10
EXP016_CAP_NEG = 12.0
EXP016_CAP_POS = 24.0

EXP018_RESIDUAL_QUANTILE = 0.90
EXP018_BASE_CUTOFF = 40.0
EXP018_PRESSURE_FEATURE = "pack_pressure"
EXP018_PRESSURE_QUANTILE = 0.75
EXP018_TIME_CUTOFF = 20
EXP018_BETA = 0.50
EXP018_BOOSTER_CAP = 8.0

RESIDUAL_SPEC = ResidualSpec(
    name="compact_l1",
    feature_set="compact",
    objective="regression_l1",
    num_leaves=31,
    min_child_samples=120,
    learning_rate=0.04,
    n_estimators=450,
)

BASE_ALPHAS = (1.10,)
LOW_CUTOFFS = (25.0,)
LOW_POS_ALPHAS = (0.80, 1.00)
NEGATIVE_RESIDUAL_QUANTILES = (0.10,)
NEGATIVE_ALPHAS = (1.10, 1.25)
HIGH_ALPHAS = (1.25, 1.45, 1.65)
HIGH_BASE_CUTOFFS = (35.0, 40.0, 45.0)
PRESSURE_FEATURES = ("orders_per_pack_station", "pack_pressure")
PRESSURE_QUANTILES = (0.75, 0.90)
HIGH_RESIDUAL_QUANTILES = (0.80, 0.90)
TIME_CUTOFFS: tuple[int | None, ...] = (16, 20)
CAP_PAIRS = ((12.0, 24.0), (16.0, 32.0))
USE_EXP018_BOOSTER = (False, True)
LAYOUT_CANDIDATE_LIMIT = 36


def candidate_name(row: dict[str, Any]) -> str:
    time_label = "all" if row["time_cutoff"] is None else f"t{int(row['time_cutoff'])}"
    boost_label = "boost" if row["use_exp018_booster"] else "noboost"
    return (
        f"b{row['base_alpha']:.2f}"
        f"_low{int(row['low_cutoff'])}a{row['low_pos_alpha']:.2f}"
        f"_negq{int(row['negative_residual_quantile'] * 100)}a{row['negative_alpha']:.2f}"
        f"_hi{int(row['high_base_cutoff'])}{row['pressure_feature']}q{int(row['pressure_quantile'] * 100)}"
        f"_rq{int(row['high_residual_quantile'] * 100)}{time_label}a{row['high_alpha']:.2f}"
        f"_cap{int(row['cap_neg'])}_{int(row['cap_pos'])}"
        f"_{boost_label}"
    )


def fit_thresholds(features: pd.DataFrame, residual_prediction: np.ndarray) -> dict[str, Any]:
    residual_quantiles = sorted(
        {
            EXP018_RESIDUAL_QUANTILE,
            *HIGH_RESIDUAL_QUANTILES,
            *NEGATIVE_RESIDUAL_QUANTILES,
        }
    )
    pressure_quantiles = sorted({EXP018_PRESSURE_QUANTILE, *PRESSURE_QUANTILES})
    return {
        "residual": {
            quantile: float(np.quantile(residual_prediction, quantile))
            for quantile in residual_quantiles
        },
        "pressure": {
            feature: {
                quantile: float(features[feature].quantile(quantile))
                for quantile in pressure_quantiles
            }
            for feature in PRESSURE_FEATURES
        },
    }


def gate_mask(
    features: pd.DataFrame,
    prediction: np.ndarray,
    residual_prediction: np.ndarray,
    thresholds: dict[str, Any],
    residual_quantile: float,
    base_cutoff: float,
    pressure_feature: str,
    pressure_quantile: float,
    time_cutoff: int | None,
) -> np.ndarray:
    mask = (
        (residual_prediction >= thresholds["residual"][residual_quantile])
        & (prediction >= base_cutoff)
        & (features[pressure_feature].to_numpy(dtype=float) >= thresholds["pressure"][pressure_feature][pressure_quantile])
    )
    if time_cutoff is not None:
        mask &= features["scenario_time_idx"].to_numpy(dtype=float) >= time_cutoff
    return mask


def exp018_gate_mask(
    features: pd.DataFrame,
    prediction: np.ndarray,
    residual_prediction: np.ndarray,
    thresholds: dict[str, Any],
) -> np.ndarray:
    return gate_mask(
        features=features,
        prediction=prediction,
        residual_prediction=residual_prediction,
        thresholds=thresholds,
        residual_quantile=EXP018_RESIDUAL_QUANTILE,
        base_cutoff=EXP018_BASE_CUTOFF,
        pressure_feature=EXP018_PRESSURE_FEATURE,
        pressure_quantile=EXP018_PRESSURE_QUANTILE,
        time_cutoff=EXP018_TIME_CUTOFF,
    )


def apply_segment_scaling(
    base_prediction: np.ndarray,
    residual_prediction: np.ndarray,
    alpha: np.ndarray,
    cap_neg: float,
    cap_pos: float,
) -> np.ndarray:
    correction = alpha * np.clip(residual_prediction, -cap_neg, cap_pos)
    return np.maximum(base_prediction + correction, 0)


def build_alpha(
    prediction: np.ndarray,
    residual_prediction: np.ndarray,
    high_mask: np.ndarray,
    low_cutoff: float,
    base_alpha: float,
    low_pos_alpha: float,
    negative_residual_threshold: float,
    negative_alpha: float,
    high_alpha: float,
) -> np.ndarray:
    alpha = np.full(len(prediction), base_alpha, dtype=float)
    low_positive = (prediction <= low_cutoff) & (residual_prediction > 0)
    negative = residual_prediction <= negative_residual_threshold
    alpha[low_positive] = low_pos_alpha
    alpha[negative] = negative_alpha
    alpha[high_mask] = high_alpha
    return alpha


def build_exp016_context(
    y: np.ndarray,
    train: pd.DataFrame,
    test: pd.DataFrame,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    fold_results: list[FoldResult | ResidualFoldResult],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[ResidualFoldResult],
]:
    scenario_folds = build_scenario_folds(train)
    layout_folds = build_layout_folds(train)

    exp014_oof, exp014_test, exp014_layout = build_exp014_predictions(
        y=y,
        x_train=x_train,
        x_test=x_test,
        train=train,
        test=test,
        fold_results=fold_results,  # type: ignore[arg-type]
    )

    train_meta, meta_cols = build_meta_features(x_train, exp014_oof, RESIDUAL_SPEC.feature_set)
    test_meta, test_cols = build_meta_features(
        x_test,
        exp014_test,
        RESIDUAL_SPEC.feature_set,
        feature_columns=meta_cols,
    )
    if meta_cols != test_cols:
        raise ValueError("Scenario meta columns are not aligned")

    residual_target = y - exp014_oof
    residual_oof, residual_test, scenario_folds_results = train_residual_model(
        residual_target=residual_target,
        train_meta=train_meta,
        folds=scenario_folds,
        spec=RESIDUAL_SPEC,
        split_name="scenario_group_kfold_exp019_rebuild",
        test_meta=test_meta,
    )
    if residual_test is None:
        raise ValueError("Residual model did not produce test predictions")

    layout_meta, _ = build_meta_features(x_train, exp014_layout, RESIDUAL_SPEC.feature_set)
    layout_residual_target = y - exp014_layout
    layout_residual_oof, _, layout_folds_results = train_residual_model(
        residual_target=layout_residual_target,
        train_meta=layout_meta,
        folds=layout_folds,
        spec=RESIDUAL_SPEC,
        split_name="layout_group_holdout_exp019_rebuild",
        test_meta=None,
    )

    exp016_oof = apply_segment_scaling(
        base_prediction=exp014_oof,
        residual_prediction=residual_oof,
        alpha=np.full(len(exp014_oof), EXP016_ALPHA, dtype=float),
        cap_neg=EXP016_CAP_NEG,
        cap_pos=EXP016_CAP_POS,
    )
    exp016_test = apply_segment_scaling(
        base_prediction=exp014_test,
        residual_prediction=residual_test,
        alpha=np.full(len(exp014_test), EXP016_ALPHA, dtype=float),
        cap_neg=EXP016_CAP_NEG,
        cap_pos=EXP016_CAP_POS,
    )
    exp016_layout = apply_segment_scaling(
        base_prediction=exp014_layout,
        residual_prediction=layout_residual_oof,
        alpha=np.full(len(exp014_layout), EXP016_ALPHA, dtype=float),
        cap_neg=EXP016_CAP_NEG,
        cap_pos=EXP016_CAP_POS,
    )

    return (
        exp014_oof,
        exp014_test,
        exp014_layout,
        exp016_oof,
        exp016_test,
        exp016_layout,
        residual_oof,
        residual_test,
        layout_residual_oof,
        [*scenario_folds_results, *layout_folds_results],
    )


def build_exp018_predictions(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    exp016_oof: np.ndarray,
    exp016_test: np.ndarray,
    exp016_layout: np.ndarray,
    residual_oof: np.ndarray,
    residual_test: np.ndarray,
    layout_residual_oof: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scenario_thresholds = fit_thresholds(x_train, residual_oof)
    layout_thresholds = fit_thresholds(x_train, layout_residual_oof)

    train_mask = exp018_gate_mask(x_train, exp016_oof, residual_oof, scenario_thresholds)
    test_mask = exp018_gate_mask(x_test, exp016_test, residual_test, scenario_thresholds)
    layout_mask = exp018_gate_mask(x_train, exp016_layout, layout_residual_oof, layout_thresholds)

    exp018_oof = apply_booster(
        prediction=exp016_oof,
        residual_prediction=residual_oof,
        mask=train_mask,
        beta=EXP018_BETA,
        booster_cap=EXP018_BOOSTER_CAP,
    )
    exp018_test = apply_booster(
        prediction=exp016_test,
        residual_prediction=residual_test,
        mask=test_mask,
        beta=EXP018_BETA,
        booster_cap=EXP018_BOOSTER_CAP,
    )
    exp018_layout = apply_booster(
        prediction=exp016_layout,
        residual_prediction=layout_residual_oof,
        mask=layout_mask,
        beta=EXP018_BETA,
        booster_cap=EXP018_BOOSTER_CAP,
    )
    return exp018_oof, exp018_test, exp018_layout


def verify_current_best(test: pd.DataFrame, prediction: np.ndarray) -> None:
    if not CURRENT_BEST_SUBMISSION_PATH.exists():
        return
    submission = pd.read_csv(CURRENT_BEST_SUBMISSION_PATH)
    if not submission["ID"].equals(test["ID"]):
        raise ValueError("EXP-018 submission IDs do not match test IDs")
    current = submission[TARGET].to_numpy(dtype=float)
    max_diff = float(np.max(np.abs(current - prediction)))
    if max_diff > 1e-8:
        raise ValueError(f"Rebuilt EXP-018 test predictions drifted: max_diff={max_diff:.12f}")


def summarize_candidate(
    y: np.ndarray,
    prediction: np.ndarray,
    exp018_prediction: np.ndarray,
    test_prediction: np.ndarray,
    exp018_test_prediction: np.ndarray,
    row: dict[str, Any],
    high_train_rate: float,
    high_test_rate: float,
    low_train_rate: float,
    negative_train_rate: float,
) -> dict[str, Any]:
    metrics = metric_block(y, prediction, exp018_prediction)
    test_metrics = test_prediction_block(test_prediction, exp018_test_prediction)
    correction = prediction - exp018_prediction
    test_correction = test_prediction - exp018_test_prediction
    changed_rate = float(np.mean(np.abs(test_correction) > 1e-10))
    payload = {
        **row,
        "candidate": candidate_name(row),
        "high_train_rate": high_train_rate,
        "high_test_rate": high_test_rate,
        "low_train_rate": low_train_rate,
        "negative_train_rate": negative_train_rate,
        "test_changed_rate": changed_rate,
        "scenario_mae": metrics["mae"],
        "scenario_delta_vs_exp018": metrics["mae"] - mae(y, exp018_prediction),
        "scenario_tail50_delta_vs_exp018": metrics["tail50_delta"],
        "scenario_low5_delta_vs_exp018": metrics["low5_delta"],
        "scenario_correction_mean_vs_exp018": float(np.mean(correction)),
        "scenario_correction_p95_vs_exp018": float(np.quantile(correction, 0.95)),
        "scenario_correction_p99_vs_exp018": float(np.quantile(correction, 0.99)),
        "layout_mae": None,
        "layout_delta_vs_exp018": None,
        "layout_tail50_delta_vs_exp018": None,
        "layout_low5_delta_vs_exp018": None,
        **test_metrics,
        "test_correction_mean_vs_exp018": float(np.mean(test_correction)),
        "test_correction_p95_vs_exp018": float(np.quantile(test_correction, 0.95)),
        "test_correction_p99_vs_exp018": float(np.quantile(test_correction, 0.99)),
        "write_submission_candidate": False,
    }
    return payload


def prediction_from_row(
    row: dict[str, Any],
    features: pd.DataFrame,
    exp014_prediction: np.ndarray,
    exp016_prediction: np.ndarray,
    exp018_prediction: np.ndarray,
    residual_prediction: np.ndarray,
    thresholds: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    high_mask = gate_mask(
        features=features,
        prediction=exp016_prediction,
        residual_prediction=residual_prediction,
        thresholds=thresholds,
        residual_quantile=float(row["high_residual_quantile"]),
        base_cutoff=float(row["high_base_cutoff"]),
        pressure_feature=str(row["pressure_feature"]),
        pressure_quantile=float(row["pressure_quantile"]),
        time_cutoff=None if pd.isna(row["time_cutoff"]) else int(row["time_cutoff"]),
    )
    low_positive = (exp016_prediction <= float(row["low_cutoff"])) & (residual_prediction > 0)
    negative_threshold = thresholds["residual"][float(row["negative_residual_quantile"])]
    negative = residual_prediction <= negative_threshold
    alpha = build_alpha(
        prediction=exp016_prediction,
        residual_prediction=residual_prediction,
        high_mask=high_mask,
        low_cutoff=float(row["low_cutoff"]),
        base_alpha=float(row["base_alpha"]),
        low_pos_alpha=float(row["low_pos_alpha"]),
        negative_residual_threshold=negative_threshold,
        negative_alpha=float(row["negative_alpha"]),
        high_alpha=float(row["high_alpha"]),
    )
    prediction = apply_segment_scaling(
        base_prediction=exp014_prediction,
        residual_prediction=residual_prediction,
        alpha=alpha,
        cap_neg=float(row["cap_neg"]),
        cap_pos=float(row["cap_pos"]),
    )
    if bool(row["use_exp018_booster"]):
        booster_mask = exp018_gate_mask(features, prediction, residual_prediction, thresholds)
        prediction = apply_booster(
            prediction=prediction,
            residual_prediction=residual_prediction,
            mask=booster_mask,
            beta=EXP018_BETA,
            booster_cap=EXP018_BOOSTER_CAP,
        )
    return prediction, high_mask, low_positive, negative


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
    residual_oof: np.ndarray,
    residual_test: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    train_thresholds = fit_thresholds(x_train, residual_oof)
    test_thresholds = fit_thresholds(x_train, residual_oof)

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
                                                        row = {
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
                                                        prediction, high_mask, low_mask, negative_mask = prediction_from_row(
                                                            row=row,
                                                            features=x_train,
                                                            exp014_prediction=exp014_oof,
                                                            exp016_prediction=exp016_oof,
                                                            exp018_prediction=exp018_oof,
                                                            residual_prediction=residual_oof,
                                                            thresholds=train_thresholds,
                                                        )
                                                        test_prediction, test_high_mask, _, _ = prediction_from_row(
                                                            row=row,
                                                            features=x_test,
                                                            exp014_prediction=exp014_test,
                                                            exp016_prediction=exp016_test,
                                                            exp018_prediction=exp018_test,
                                                            residual_prediction=residual_test,
                                                            thresholds=test_thresholds,
                                                        )
                                                        rows.append(
                                                            summarize_candidate(
                                                                y=y,
                                                                prediction=prediction,
                                                                exp018_prediction=exp018_oof,
                                                                test_prediction=test_prediction,
                                                                exp018_test_prediction=exp018_test,
                                                                row=row,
                                                                high_train_rate=float(high_mask.mean()),
                                                                high_test_rate=float(test_high_mask.mean()),
                                                                low_train_rate=float(low_mask.mean()),
                                                                negative_train_rate=float(negative_mask.mean()),
                                                            )
                                                        )
    return rows


def select_for_layout(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in rows
        if row["scenario_delta_vs_exp018"] <= 0.0005
        and row["test_p99"] <= 65.0
        and row["test_max"] <= 105.0
        and row["scenario_low5_delta_vs_exp018"] <= 0.03
        and row["test_changed_rate"] <= 0.85
    ]
    candidates.sort(key=lambda row: (row["scenario_mae"], row["test_p99"], row["test_max"]))
    return candidates[:LAYOUT_CANDIDATE_LIMIT]


def attach_layout_metrics(
    rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    y: np.ndarray,
    x_train: pd.DataFrame,
    exp014_layout: np.ndarray,
    exp016_layout: np.ndarray,
    exp018_layout: np.ndarray,
    layout_residual_oof: np.ndarray,
) -> None:
    row_by_name = {row["candidate"]: row for row in rows}
    thresholds = fit_thresholds(x_train, layout_residual_oof)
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
        metrics = metric_block(y, prediction, exp018_layout)
        target_row = row_by_name[row["candidate"]]
        target_row["layout_mae"] = metrics["mae"]
        target_row["layout_delta_vs_exp018"] = metrics["mae"] - mae(y, exp018_layout)
        target_row["layout_tail50_delta_vs_exp018"] = metrics["tail50_delta"]
        target_row["layout_low5_delta_vs_exp018"] = metrics["low5_delta"]


def choose_candidate(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        row
        for row in rows
        if row["layout_delta_vs_exp018"] is not None
        and row["scenario_delta_vs_exp018"] <= -0.0005
        and row["layout_delta_vs_exp018"] <= 0.001
        and row["scenario_low5_delta_vs_exp018"] <= 0.03
        and row["test_p99"] <= 65.0
        and row["test_max"] <= 105.0
        and row["test_changed_rate"] <= 0.85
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
    fold_results: list[FoldResult | ResidualFoldResult],
    selected_rows: list[dict[str, Any]],
    chosen_candidate: dict[str, Any] | None,
    wrote_submission: bool,
    exp018_scenario_mae: float,
    exp018_layout_mae: float,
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
        "current_best_public": CURRENT_BEST_PUBLIC,
        "exp018_scenario_mae": exp018_scenario_mae,
        "exp018_layout_mae": exp018_layout_mae,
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
        "exp014_spec_name": EXP014_SPEC_NAME,
        "exp014_shrinkage": EXP014_SHRINKAGE,
        "exp014_cap": EXP014_CAP,
        "exp014_submission_path": str(EXP014_SUBMISSION_PATH.relative_to(PROJECT_ROOT)),
        "residual_seed": RESIDUAL_SEED,
        "compact_columns": COMPACT_COLUMNS,
        "residual_spec": asdict(RESIDUAL_SPEC),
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

    top_rows = sorted(rows, key=lambda row: row["scenario_mae"])[:25]
    layout_rows = sorted(
        [row for row in rows if row["layout_delta_vs_exp018"] is not None],
        key=lambda row: row["scenario_mae"],
    )
    lines = [
        "# EXP-019 Segment-Wise Residual Scaling Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        f"- current_best_model: `{CURRENT_BEST_MODEL}`",
        f"- current_best_public: `{CURRENT_BEST_PUBLIC:.10f}`",
        f"- exp018_scenario_mae: `{exp018_scenario_mae:.6f}`",
        f"- exp018_layout_mae: `{exp018_layout_mae:.6f}`",
        f"- chosen_candidate: `{chosen_candidate['candidate'] if chosen_candidate else None}`",
        f"- wrote_submission: `{wrote_submission}`",
        "- wrote_root_submission: `False`",
        "",
        "## Top Scenario Candidates",
        "",
        "| candidate | scenario_mae | delta_vs_exp018 | layout_delta_vs_exp018 | low5_delta | changed | high_test | test_p99 | test_max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in top_rows:
        layout_delta = row["layout_delta_vs_exp018"]
        layout_delta_text = f"{layout_delta:.6f}" if layout_delta is not None else ""
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_mae']:.6f} | "
            f"{row['scenario_delta_vs_exp018']:.6f} | "
            f"{layout_delta_text} | "
            f"{row['scenario_low5_delta_vs_exp018']:.6f} | "
            f"{row['test_changed_rate']:.6f} | "
            f"{row['high_test_rate']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Layout-Stressed Candidates",
            "",
            "| candidate | scenario_delta_vs_exp018 | layout_delta_vs_exp018 | low5_delta | test_p99 | test_max |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in layout_rows:
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_delta_vs_exp018']:.6f} | "
            f"{row['layout_delta_vs_exp018']:.6f} | "
            f"{row['scenario_low5_delta_vs_exp018']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} |"
        )

    lines.extend(["", "## Decision Notes", ""])
    if chosen_candidate:
        lines.append("- A segment-wise residual scaling candidate passed the local/layout gate and was written as an EXP-019 submission candidate.")
    else:
        lines.append("- No segment-wise candidate passed the local/layout gate. Keep EXP-018 as the active submission.")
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
    verify_current_best(test, exp018_test)
    exp018_scenario_mae = mae(y, exp018_oof)
    exp018_layout_mae = mae(y, exp018_layout)
    print(f"EXP-018 scenario MAE rebuilt: {exp018_scenario_mae:.6f}", flush=True)
    print(f"EXP-018 layout stress rebuilt: {exp018_layout_mae:.6f}", flush=True)

    print("Building segment-wise scaling candidates", flush=True)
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
        layout_residual_oof=layout_residual_oof,
    )

    chosen_candidate = choose_candidate(rows)
    wrote_submission = chosen_candidate is not None
    if chosen_candidate:
        chosen_candidate["write_submission_candidate"] = True
        train_thresholds = fit_thresholds(x_train, residual_oof)
        test_prediction, _, _, _ = prediction_from_row(
            row=chosen_candidate,
            features=x_test,
            exp014_prediction=exp014_test,
            exp016_prediction=exp016_test,
            exp018_prediction=exp018_test,
            residual_prediction=residual_test,
            thresholds=train_thresholds,
        )
        write_submission(test=test, sample_submission=sample_submission, prediction=test_prediction)

    write_outputs(
        rows=rows,
        fold_results=fold_results,
        selected_rows=selected_rows,
        chosen_candidate=chosen_candidate,
        wrote_submission=wrote_submission,
        exp018_scenario_mae=exp018_scenario_mae,
        exp018_layout_mae=exp018_layout_mae,
    )

    best_scenario = min(rows, key=lambda row: row["scenario_mae"])
    print("", flush=True)
    print(f"Current best EXP-018 scenario MAE: {exp018_scenario_mae:.6f}", flush=True)
    print(
        f"Best scenario candidate: {best_scenario['candidate']} "
        f"mae={best_scenario['scenario_mae']:.6f}, "
        f"delta_vs_exp018={best_scenario['scenario_delta_vs_exp018']:.6f}",
        flush=True,
    )
    if chosen_candidate:
        print(
            f"Submission candidate: {chosen_candidate['candidate']} "
            f"scenario_delta_vs_exp018={chosen_candidate['scenario_delta_vs_exp018']:.6f}, "
            f"layout_delta_vs_exp018={chosen_candidate['layout_delta_vs_exp018']:.6f}",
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
