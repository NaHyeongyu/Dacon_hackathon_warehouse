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
from lightgbm import LGBMClassifier, LGBMRegressor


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
    build_operation_with_layout_queue_time_context,
    operation_feature_columns,
)
from src.modeling import LGBM_BASELINE_PARAMS, mae, package_versions  # noqa: E402
from src.paths import SUBMISSION_DIR  # noqa: E402
from src.splits import group_kfold_indices  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
SUMMARY_CSV = REPORT_DIR / "tail_aware_summary.csv"
SUMMARY_JSON = REPORT_DIR / "tail_aware_summary.json"
SUMMARY_MD = REPORT_DIR / "tail_aware_summary.md"
SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp011_tail_aware_two_stage.csv"
ROOT_SUBMISSION_PATH = PROJECT_ROOT / "submission.csv"
BASE_OOF_PATH = REPORT_DIR / "error_diagnostics_oof.csv"
BASE_SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp009_fs04_core15_l1_seed_ensemble.csv"

EXPERIMENT_NAME = "EXP-011"
BASE_MODEL_NAME = "EXP-009 FS-04 core15 regression_l1 seed ensemble"
BASE_SCENARIO_MAE = 8.792140
BASE_LAYOUT_MAE = 8.798772
BASE_PUBLIC_SCORE = 10.2511186749

TAIL_THRESHOLDS = (45.0, 50.0, 60.0)
TAIL_OBJECTIVES = ("regression_l1", "quantile_q60", "quantile_q70")
ALPHAS = (0.05, 0.10, 0.20, 0.30, 0.50)
TAIL_SEED = 42
LAYOUT_PAIR_LIMIT = 4


@dataclass(frozen=True)
class FoldResult:
    split: str
    model_role: str
    threshold: float | None
    objective: str
    fold: int
    train_rows: int
    valid_rows: int
    train_tail_rows: int
    valid_tail_rows: int
    best_iteration: int
    valid_score: float


@dataclass(frozen=True)
class TailPrediction:
    oof: np.ndarray
    test: np.ndarray | None


def quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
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


def base_regressor_params(seed: int) -> dict[str, Any]:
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


def tail_regressor_params(seed: int, objective: str) -> dict[str, Any]:
    params = dict(LGBM_BASELINE_PARAMS)
    params.update(
        {
            "random_state": seed,
            "bagging_seed": seed,
            "feature_fraction_seed": seed,
            "data_random_seed": seed,
            "learning_rate": 0.05,
            "n_estimators": 400,
        }
    )
    if objective == "regression_l1":
        params["objective"] = "regression_l1"
    elif objective == "quantile_q60":
        params["objective"] = "quantile"
        params["alpha"] = 0.60
    elif objective == "quantile_q70":
        params["objective"] = "quantile"
        params["alpha"] = 0.70
    else:
        raise ValueError(f"Unsupported tail objective: {objective}")
    return params


def classifier_params(seed: int, scale_pos_weight: float) -> dict[str, Any]:
    return {
        "objective": "binary",
        "metric": "binary_logloss",
        "n_estimators": 350,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": -1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "min_child_samples": 30,
        "force_col_wise": True,
        "scale_pos_weight": scale_pos_weight,
        "random_state": seed,
        "bagging_seed": seed,
        "feature_fraction_seed": seed,
        "data_random_seed": seed,
        "n_jobs": -1,
        "verbose": -1,
    }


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


def load_base_oof(train: pd.DataFrame) -> np.ndarray:
    if not BASE_OOF_PATH.exists():
        raise FileNotFoundError(
            f"{BASE_OOF_PATH.relative_to(PROJECT_ROOT)} is required. Run `make error-diagnostics` first."
        )
    base_oof = pd.read_csv(BASE_OOF_PATH)
    if not base_oof["ID"].equals(train["ID"]):
        raise ValueError("Base OOF IDs do not match train IDs")
    return base_oof["prediction"].to_numpy(dtype=float)


def load_base_test(test: pd.DataFrame) -> np.ndarray:
    base_path = BASE_SUBMISSION_PATH if BASE_SUBMISSION_PATH.exists() else ROOT_SUBMISSION_PATH
    if not base_path.exists():
        raise FileNotFoundError("Base submission prediction file does not exist")
    submission = pd.read_csv(base_path)
    if not submission["ID"].equals(test["ID"]):
        raise ValueError("Base submission IDs do not match test IDs")
    return submission[TARGET].to_numpy(dtype=float)


def build_scenario_folds(train: pd.DataFrame) -> list[list[int]]:
    return group_kfold_indices(
        train["scenario_id"].astype(str).tolist(),
        N_SPLITS,
        RANDOM_STATE,
    )


def build_layout_folds(train: pd.DataFrame) -> list[list[int]]:
    return group_kfold_indices(
        train["layout_id"].astype(str).tolist(),
        N_SPLITS,
        RANDOM_STATE,
    )


def train_base_single_seed(
    y: np.ndarray,
    features: pd.DataFrame,
    folds: list[list[int]],
    split_name: str,
    fold_results: list[FoldResult],
) -> np.ndarray:
    all_indices = np.arange(len(y))
    oof = np.zeros(len(y), dtype=float)
    params = base_regressor_params(TAIL_SEED)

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
        score = mae(y[valid_indices], np.maximum(prediction, 0))
        fold_results.append(
            FoldResult(
                split=split_name,
                model_role="base_single_seed",
                threshold=None,
                objective="regression_l1",
                fold=fold,
                train_rows=len(train_indices),
                valid_rows=len(valid_indices),
                train_tail_rows=0,
                valid_tail_rows=0,
                best_iteration=int(model.best_iteration_ or params["n_estimators"]),
                valid_score=score,
            )
        )
        print(
            f"{split_name} | base single seed | fold {fold}: mae={score:.6f}, "
            f"best_iter={int(model.best_iteration_ or params['n_estimators'])}",
            flush=True,
        )

    return np.maximum(oof, 0)


def train_tail_classifiers(
    y: np.ndarray,
    features: pd.DataFrame,
    test_features: pd.DataFrame | None,
    folds: list[list[int]],
    thresholds: tuple[float, ...],
    split_name: str,
    fold_results: list[FoldResult],
) -> dict[float, TailPrediction]:
    all_indices = np.arange(len(y))
    predictions: dict[float, TailPrediction] = {}

    for threshold in thresholds:
        print(f"{split_name} | classifier threshold={threshold:g}", flush=True)
        target = (y >= threshold).astype(int)
        oof = np.zeros(len(y), dtype=float)
        test_prediction = np.zeros(len(test_features), dtype=float) if test_features is not None else None

        for fold, valid_indices_list in enumerate(folds, start=1):
            valid_indices = np.array(valid_indices_list, dtype=int)
            train_indices = np.setdiff1d(all_indices, valid_indices, assume_unique=False)
            positives = int(target[train_indices].sum())
            negatives = int(len(train_indices) - positives)
            scale_pos_weight = negatives / max(positives, 1)

            model = LGBMClassifier(**classifier_params(TAIL_SEED, scale_pos_weight))
            model.fit(
                features.iloc[train_indices],
                target[train_indices],
                eval_set=[(features.iloc[valid_indices], target[valid_indices])],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )

            valid_probability = model.predict_proba(
                features.iloc[valid_indices],
                num_iteration=model.best_iteration_,
            )[:, 1]
            oof[valid_indices] = valid_probability
            if test_features is not None and test_prediction is not None:
                test_prediction += (
                    model.predict_proba(test_features, num_iteration=model.best_iteration_)[:, 1]
                    / N_SPLITS
                )

            fold_results.append(
                FoldResult(
                    split=split_name,
                    model_role="tail_classifier",
                    threshold=threshold,
                    objective="binary",
                    fold=fold,
                    train_rows=len(train_indices),
                    valid_rows=len(valid_indices),
                    train_tail_rows=positives,
                    valid_tail_rows=int(target[valid_indices].sum()),
                    best_iteration=int(model.best_iteration_ or 350),
                    valid_score=float(np.mean(valid_probability)),
                )
            )
            print(
                f"{split_name} | classifier tau={threshold:g} | fold {fold}: "
                f"valid_tail_rate={target[valid_indices].mean():.4f}, "
                f"prob_mean={valid_probability.mean():.4f}",
                flush=True,
            )

        predictions[threshold] = TailPrediction(oof=oof, test=test_prediction)

    return predictions


def train_tail_regressors(
    y: np.ndarray,
    features: pd.DataFrame,
    test_features: pd.DataFrame | None,
    folds: list[list[int]],
    pairs: tuple[tuple[float, str], ...],
    split_name: str,
    fold_results: list[FoldResult],
) -> dict[tuple[float, str], TailPrediction]:
    all_indices = np.arange(len(y))
    predictions: dict[tuple[float, str], TailPrediction] = {}

    for threshold, objective in pairs:
        print(f"{split_name} | tail regressor threshold={threshold:g}, objective={objective}", flush=True)
        params = tail_regressor_params(TAIL_SEED, objective)
        oof = np.zeros(len(y), dtype=float)
        test_prediction = np.zeros(len(test_features), dtype=float) if test_features is not None else None

        for fold, valid_indices_list in enumerate(folds, start=1):
            valid_indices = np.array(valid_indices_list, dtype=int)
            train_indices = np.setdiff1d(all_indices, valid_indices, assume_unique=False)
            train_tail_indices = train_indices[y[train_indices] >= threshold]
            valid_tail_indices = valid_indices[y[valid_indices] >= threshold]
            if len(train_tail_indices) == 0:
                raise ValueError(f"No train tail rows for threshold {threshold:g}")

            model = LGBMRegressor(**params)
            eval_set = None
            callbacks: list[Any] = []
            if len(valid_tail_indices) > 0:
                eval_set = [(features.iloc[valid_tail_indices], y[valid_tail_indices])]
                callbacks = [lgb.early_stopping(30, verbose=False)]

            model.fit(
                features.iloc[train_tail_indices],
                y[train_tail_indices],
                eval_set=eval_set,
                eval_metric="mae",
                callbacks=callbacks,
            )

            valid_prediction = model.predict(
                features.iloc[valid_indices],
                num_iteration=model.best_iteration_,
            )
            oof[valid_indices] = valid_prediction
            if test_features is not None and test_prediction is not None:
                test_prediction += model.predict(
                    test_features,
                    num_iteration=model.best_iteration_,
                ) / N_SPLITS

            valid_tail_score = (
                mae(y[valid_tail_indices], model.predict(features.iloc[valid_tail_indices], num_iteration=model.best_iteration_))
                if len(valid_tail_indices) > 0
                else float("nan")
            )
            fold_results.append(
                FoldResult(
                    split=split_name,
                    model_role="tail_regressor",
                    threshold=threshold,
                    objective=objective,
                    fold=fold,
                    train_rows=len(train_tail_indices),
                    valid_rows=len(valid_indices),
                    train_tail_rows=len(train_tail_indices),
                    valid_tail_rows=len(valid_tail_indices),
                    best_iteration=int(model.best_iteration_ or params["n_estimators"]),
                    valid_score=valid_tail_score,
                )
            )
            print(
                f"{split_name} | tail reg tau={threshold:g} {objective} | fold {fold}: "
                f"train_tail={len(train_tail_indices)}, valid_tail={len(valid_tail_indices)}, "
                f"tail_mae={valid_tail_score:.6f}",
                flush=True,
            )

        predictions[(threshold, objective)] = TailPrediction(oof=oof, test=test_prediction)

    return predictions


def corrected_prediction(
    base_prediction: np.ndarray,
    tail_probability: np.ndarray,
    tail_prediction: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    correction = alpha * tail_probability * np.maximum(0, tail_prediction - base_prediction)
    prediction = np.maximum(base_prediction + correction, 0)
    return prediction, correction


def metric_block(y: np.ndarray, prediction: np.ndarray, base_prediction: np.ndarray) -> dict[str, float | int]:
    residual = prediction - y
    correction = prediction - base_prediction
    q = quantiles(prediction)
    correction_q = quantiles(correction)
    tail50 = y >= 50
    tail60 = y >= 60
    low5 = y < 5
    return {
        "mae": mae(y, prediction),
        "delta_vs_base": mae(y, prediction) - mae(y, base_prediction),
        "bias_pred_minus_true": float(np.mean(residual)),
        "pred_mean": q["mean"],
        "pred_p50": q["p50"],
        "pred_p95": q["p95"],
        "pred_p99": q["p99"],
        "pred_max": q["max"],
        "correction_mean": correction_q["mean"],
        "correction_p95": correction_q["p95"],
        "correction_p99": correction_q["p99"],
        "tail50_rows": int(tail50.sum()),
        "tail50_mae": mae(y[tail50], prediction[tail50]),
        "tail50_delta": mae(y[tail50], prediction[tail50]) - mae(y[tail50], base_prediction[tail50]),
        "tail50_bias": float(np.mean(residual[tail50])),
        "tail60_rows": int(tail60.sum()),
        "tail60_mae": mae(y[tail60], prediction[tail60]),
        "tail60_delta": mae(y[tail60], prediction[tail60]) - mae(y[tail60], base_prediction[tail60]),
        "low5_rows": int(low5.sum()),
        "low5_mae": mae(y[low5], prediction[low5]),
        "low5_delta": mae(y[low5], prediction[low5]) - mae(y[low5], base_prediction[low5]),
    }


def test_prediction_block(prediction: np.ndarray, base_prediction: np.ndarray) -> dict[str, float]:
    q = quantiles(prediction)
    correction_q = quantiles(prediction - base_prediction)
    return {
        "test_mean": q["mean"],
        "test_p50": q["p50"],
        "test_p95": q["p95"],
        "test_p99": q["p99"],
        "test_max": q["max"],
        "test_correction_mean": correction_q["mean"],
        "test_correction_p95": correction_q["p95"],
        "test_correction_p99": correction_q["p99"],
    }


def scenario_rows(
    y: np.ndarray,
    base_prediction: np.ndarray,
    base_test_prediction: np.ndarray,
    classifier_predictions: dict[float, TailPrediction],
    regressor_predictions: dict[tuple[float, str], TailPrediction],
) -> tuple[list[dict[str, Any]], dict[tuple[float, str, float], np.ndarray]]:
    rows: list[dict[str, Any]] = []
    test_predictions: dict[tuple[float, str, float], np.ndarray] = {}

    base_metrics = metric_block(y, base_prediction, base_prediction)
    base_test_metrics = test_prediction_block(base_test_prediction, base_test_prediction)
    rows.append(
        {
            "experiment": EXPERIMENT_NAME,
            "candidate": "base_exp009",
            "threshold": None,
            "objective": "base",
            "alpha": 0.0,
            "scenario_mae": base_metrics["mae"],
            "scenario_delta": 0.0,
            "scenario_bias": base_metrics["bias_pred_minus_true"],
            "scenario_tail50_mae": base_metrics["tail50_mae"],
            "scenario_tail50_delta": 0.0,
            "scenario_tail50_bias": base_metrics["tail50_bias"],
            "scenario_tail60_mae": base_metrics["tail60_mae"],
            "scenario_tail60_delta": 0.0,
            "scenario_low5_mae": base_metrics["low5_mae"],
            "scenario_low5_delta": 0.0,
            "scenario_pred_mean": base_metrics["pred_mean"],
            "scenario_pred_p95": base_metrics["pred_p95"],
            "scenario_pred_p99": base_metrics["pred_p99"],
            "scenario_pred_max": base_metrics["pred_max"],
            "scenario_correction_mean": 0.0,
            "scenario_correction_p95": 0.0,
            "scenario_correction_p99": 0.0,
            "layout_mae": None,
            "layout_delta": None,
            "layout_tail50_mae": None,
            "layout_tail50_delta": None,
            "layout_low5_mae": None,
            "layout_low5_delta": None,
            **base_test_metrics,
            "selected_for_layout": False,
            "write_submission_candidate": False,
        }
    )

    for key, tail_prediction in regressor_predictions.items():
        threshold, objective = key
        probability = classifier_predictions[threshold]
        if probability.test is None or tail_prediction.test is None:
            raise ValueError("Scenario tail predictions must include test predictions")

        for alpha in ALPHAS:
            prediction, _ = corrected_prediction(
                base_prediction=base_prediction,
                tail_probability=probability.oof,
                tail_prediction=tail_prediction.oof,
                alpha=alpha,
            )
            test_prediction, _ = corrected_prediction(
                base_prediction=base_test_prediction,
                tail_probability=probability.test,
                tail_prediction=tail_prediction.test,
                alpha=alpha,
            )
            metrics = metric_block(y, prediction, base_prediction)
            test_metrics = test_prediction_block(test_prediction, base_test_prediction)
            candidate_key = (threshold, objective, alpha)
            test_predictions[candidate_key] = test_prediction
            rows.append(
                {
                    "experiment": EXPERIMENT_NAME,
                    "candidate": f"tau{threshold:g}_{objective}_a{alpha:.2f}",
                    "threshold": threshold,
                    "objective": objective,
                    "alpha": alpha,
                    "scenario_mae": metrics["mae"],
                    "scenario_delta": metrics["delta_vs_base"],
                    "scenario_bias": metrics["bias_pred_minus_true"],
                    "scenario_tail50_mae": metrics["tail50_mae"],
                    "scenario_tail50_delta": metrics["tail50_delta"],
                    "scenario_tail50_bias": metrics["tail50_bias"],
                    "scenario_tail60_mae": metrics["tail60_mae"],
                    "scenario_tail60_delta": metrics["tail60_delta"],
                    "scenario_low5_mae": metrics["low5_mae"],
                    "scenario_low5_delta": metrics["low5_delta"],
                    "scenario_pred_mean": metrics["pred_mean"],
                    "scenario_pred_p95": metrics["pred_p95"],
                    "scenario_pred_p99": metrics["pred_p99"],
                    "scenario_pred_max": metrics["pred_max"],
                    "scenario_correction_mean": metrics["correction_mean"],
                    "scenario_correction_p95": metrics["correction_p95"],
                    "scenario_correction_p99": metrics["correction_p99"],
                    "layout_mae": None,
                    "layout_delta": None,
                    "layout_tail50_mae": None,
                    "layout_tail50_delta": None,
                    "layout_low5_mae": None,
                    "layout_low5_delta": None,
                    **test_metrics,
                    "selected_for_layout": False,
                    "write_submission_candidate": False,
                }
            )

    return rows, test_predictions


def select_layout_pairs(summary_rows: list[dict[str, Any]]) -> tuple[tuple[float, str], ...]:
    candidate_rows = [
        row
        for row in summary_rows
        if row["threshold"] is not None and row["scenario_delta"] < 0
    ]
    if not candidate_rows:
        candidate_rows = [row for row in summary_rows if row["threshold"] is not None]
    candidate_rows.sort(key=lambda row: (row["scenario_mae"], row["test_p99"]))

    selected: list[tuple[float, str]] = []
    for row in candidate_rows:
        pair = (float(row["threshold"]), str(row["objective"]))
        if pair not in selected:
            selected.append(pair)
        if len(selected) >= LAYOUT_PAIR_LIMIT:
            break
    return tuple(selected)


def attach_layout_metrics(
    summary_rows: list[dict[str, Any]],
    y: np.ndarray,
    base_layout_prediction: np.ndarray,
    classifier_predictions: dict[float, TailPrediction],
    regressor_predictions: dict[tuple[float, str], TailPrediction],
    selected_pairs: tuple[tuple[float, str], ...],
) -> None:
    base_metrics = metric_block(y, base_layout_prediction, base_layout_prediction)
    for row in summary_rows:
        if row["candidate"] == "base_exp009":
            row["layout_mae"] = base_metrics["mae"]
            row["layout_delta"] = 0.0
            row["layout_tail50_mae"] = base_metrics["tail50_mae"]
            row["layout_tail50_delta"] = 0.0
            row["layout_low5_mae"] = base_metrics["low5_mae"]
            row["layout_low5_delta"] = 0.0
            continue

        if row["threshold"] is None:
            continue
        pair = (float(row["threshold"]), str(row["objective"]))
        if pair not in selected_pairs:
            continue
        prediction, _ = corrected_prediction(
            base_prediction=base_layout_prediction,
            tail_probability=classifier_predictions[pair[0]].oof,
            tail_prediction=regressor_predictions[pair].oof,
            alpha=float(row["alpha"]),
        )
        metrics = metric_block(y, prediction, base_layout_prediction)
        row["layout_mae"] = metrics["mae"]
        row["layout_delta"] = metrics["delta_vs_base"]
        row["layout_tail50_mae"] = metrics["tail50_mae"]
        row["layout_tail50_delta"] = metrics["tail50_delta"]
        row["layout_low5_mae"] = metrics["low5_mae"]
        row["layout_low5_delta"] = metrics["low5_delta"]
        row["selected_for_layout"] = True


def choose_submission_candidate(summary_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        row
        for row in summary_rows
        if row["threshold"] is not None
        and row["layout_delta"] is not None
        and row["scenario_delta"] < -0.005
        and row["layout_delta"] <= 0.0
        and row["test_p99"] <= 80.0
        and row["test_max"] <= 180.0
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda row: (row["scenario_mae"], row["layout_mae"], row["test_p99"]))
    return candidates[0]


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

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    submission = sample_submission.copy()
    submission[TARGET] = np.maximum(prediction, 0)
    submission.to_csv(SUBMISSION_PATH, index=False, encoding="utf-8")
    if write_root:
        submission.to_csv(ROOT_SUBMISSION_PATH, index=False, encoding="utf-8")


def write_outputs(
    summary_rows: list[dict[str, Any]],
    fold_results: list[FoldResult],
    selected_pairs: tuple[tuple[float, str], ...],
    chosen_candidate: dict[str, Any] | None,
    wrote_submission: bool,
    wrote_root: bool,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = list(summary_rows[0])
    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": EXPERIMENT_NAME,
        "base_model": BASE_MODEL_NAME,
        "base_scenario_mae": BASE_SCENARIO_MAE,
        "base_layout_mae": BASE_LAYOUT_MAE,
        "base_public_score": BASE_PUBLIC_SCORE,
        "tail_thresholds": TAIL_THRESHOLDS,
        "tail_objectives": TAIL_OBJECTIVES,
        "alphas": ALPHAS,
        "tail_seed": TAIL_SEED,
        "layout_pair_limit": LAYOUT_PAIR_LIMIT,
        "selected_layout_pairs": selected_pairs,
        "chosen_candidate": chosen_candidate,
        "wrote_submission": wrote_submission,
        "submission_path": str(SUBMISSION_PATH.relative_to(PROJECT_ROOT)) if wrote_submission else None,
        "wrote_root_submission": wrote_root,
        "environment": package_versions(),
        "summary": summary_rows,
        "folds": [asdict(result) for result in fold_results],
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")

    top_rows = sorted(
        [row for row in summary_rows if row["threshold"] is not None],
        key=lambda row: row["scenario_mae"],
    )[:15]
    layout_rows = sorted(
        [row for row in summary_rows if row["layout_delta"] is not None and row["threshold"] is not None],
        key=lambda row: row["scenario_mae"],
    )
    base_row = next(row for row in summary_rows if row["candidate"] == "base_exp009")

    lines = [
        "# EXP-011 Tail-Aware Two-Stage Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        f"- base_model: `{BASE_MODEL_NAME}`",
        f"- base_scenario_mae: `{base_row['scenario_mae']:.6f}`",
        f"- layout_stress_base_mae_single_seed: `{base_row['layout_mae']:.6f}`",
        f"- selected_layout_pairs: `{selected_pairs}`",
        f"- chosen_candidate: `{chosen_candidate['candidate'] if chosen_candidate else None}`",
        f"- wrote_submission: `{wrote_submission}`",
        f"- wrote_root_submission: `{wrote_root}`",
        "",
        "## Top Scenario Candidates",
        "",
        "| candidate | scenario_mae | delta | tail50_delta | low5_delta | test_p99 | test_max | layout_delta |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in top_rows:
        layout_delta = row["layout_delta"]
        layout_delta_text = f"{layout_delta:.6f}" if layout_delta is not None else ""
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_mae']:.6f} | "
            f"{row['scenario_delta']:.6f} | "
            f"{row['scenario_tail50_delta']:.6f} | "
            f"{row['scenario_low5_delta']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} | "
            f"{layout_delta_text} |"
        )

    lines.extend(
        [
            "",
            "## Layout-Stressed Candidates",
            "",
            "| candidate | scenario_delta | layout_delta | scenario_mae | layout_mae | test_p99 | test_max |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in layout_rows:
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_delta']:.6f} | "
            f"{row['layout_delta']:.6f} | "
            f"{row['scenario_mae']:.6f} | "
            f"{row['layout_mae']:.6f} | "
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
    if chosen_candidate:
        lines.append(
            "- A candidate passed the conservative validation gate, so an EXP-011 submission file was written."
        )
    else:
        lines.append(
            "- No candidate passed the conservative validation gate. Keep the current EXP-009 root `submission.csv`."
        )
    lines.append("- Layout stress in this script uses a single-seed base model for cost control; if a candidate is close, rerun a full seed version before trusting it.")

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

    base_scenario_prediction = np.maximum(load_base_oof(train), 0)
    base_test_prediction = np.maximum(load_base_test(test), 0)
    scenario_base_mae = mae(y, base_scenario_prediction)
    if abs(scenario_base_mae - BASE_SCENARIO_MAE) > 0.001:
        raise ValueError(f"Base scenario MAE drifted: {scenario_base_mae:.6f}")

    fold_results: list[FoldResult] = []
    scenario_folds = build_scenario_folds(train)
    layout_folds = build_layout_folds(train)

    all_pairs = tuple(
        (threshold, objective)
        for threshold in TAIL_THRESHOLDS
        for objective in TAIL_OBJECTIVES
    )

    print("Training scenario tail classifiers", flush=True)
    scenario_classifiers = train_tail_classifiers(
        y=y,
        features=x_train,
        test_features=x_test,
        folds=scenario_folds,
        thresholds=TAIL_THRESHOLDS,
        split_name="scenario_group_kfold",
        fold_results=fold_results,
    )
    print("Training scenario tail regressors", flush=True)
    scenario_regressors = train_tail_regressors(
        y=y,
        features=x_train,
        test_features=x_test,
        folds=scenario_folds,
        pairs=all_pairs,
        split_name="scenario_group_kfold",
        fold_results=fold_results,
    )
    summary_rows, test_predictions = scenario_rows(
        y=y,
        base_prediction=base_scenario_prediction,
        base_test_prediction=base_test_prediction,
        classifier_predictions=scenario_classifiers,
        regressor_predictions=scenario_regressors,
    )

    selected_pairs = select_layout_pairs(summary_rows)
    print(f"Selected for layout stress: {selected_pairs}", flush=True)

    print("Training layout single-seed base", flush=True)
    base_layout_prediction = train_base_single_seed(
        y=y,
        features=x_train,
        folds=layout_folds,
        split_name="layout_group_holdout",
        fold_results=fold_results,
    )
    selected_thresholds = tuple(sorted({pair[0] for pair in selected_pairs}))
    print("Training layout tail classifiers", flush=True)
    layout_classifiers = train_tail_classifiers(
        y=y,
        features=x_train,
        test_features=None,
        folds=layout_folds,
        thresholds=selected_thresholds,
        split_name="layout_group_holdout",
        fold_results=fold_results,
    )
    print("Training layout tail regressors", flush=True)
    layout_regressors = train_tail_regressors(
        y=y,
        features=x_train,
        test_features=None,
        folds=layout_folds,
        pairs=selected_pairs,
        split_name="layout_group_holdout",
        fold_results=fold_results,
    )
    attach_layout_metrics(
        summary_rows=summary_rows,
        y=y,
        base_layout_prediction=base_layout_prediction,
        classifier_predictions=layout_classifiers,
        regressor_predictions=layout_regressors,
        selected_pairs=selected_pairs,
    )

    chosen_candidate = choose_submission_candidate(summary_rows)
    wrote_submission = chosen_candidate is not None
    wrote_root = False
    if chosen_candidate:
        key = (
            float(chosen_candidate["threshold"]),
            str(chosen_candidate["objective"]),
            float(chosen_candidate["alpha"]),
        )
        summary_key = next(
            row
            for row in summary_rows
            if row["candidate"] == chosen_candidate["candidate"]
        )
        summary_key["write_submission_candidate"] = True
        write_submission(
            test=test,
            sample_submission=sample_submission,
            prediction=test_predictions[key],
            write_root=wrote_root,
        )

    write_outputs(
        summary_rows=summary_rows,
        fold_results=fold_results,
        selected_pairs=selected_pairs,
        chosen_candidate=chosen_candidate,
        wrote_submission=wrote_submission,
        wrote_root=wrote_root,
    )

    best_scenario = min(
        [row for row in summary_rows if row["threshold"] is not None],
        key=lambda row: row["scenario_mae"],
    )
    print("", flush=True)
    print(f"Base scenario MAE: {scenario_base_mae:.6f}", flush=True)
    print(
        f"Best scenario candidate: {best_scenario['candidate']} "
        f"mae={best_scenario['scenario_mae']:.6f}, "
        f"delta={best_scenario['scenario_delta']:.6f}",
        flush=True,
    )
    if chosen_candidate:
        print(
            f"Submission candidate: {chosen_candidate['candidate']} "
            f"scenario_delta={chosen_candidate['scenario_delta']:.6f}, "
            f"layout_delta={chosen_candidate['layout_delta']:.6f}",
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
