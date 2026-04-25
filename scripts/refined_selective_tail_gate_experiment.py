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
SUMMARY_CSV = REPORT_DIR / "refined_selective_tail_gate_summary.csv"
SUMMARY_JSON = REPORT_DIR / "refined_selective_tail_gate_summary.json"
SUMMARY_MD = REPORT_DIR / "refined_selective_tail_gate_summary.md"
SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp013_refined_selective_tail_gate.csv"
ROOT_SUBMISSION_PATH = PROJECT_ROOT / "submission.csv"

EXPERIMENT_NAME = "EXP-013"
CURRENT_BEST_MODEL = "EXP-012 selective tail gate"
CURRENT_BEST_PUBLIC = 10.2338212757
CURRENT_BEST_SCENARIO_MAE = 8.779961
CURRENT_BEST_LAYOUT_STRESS_MAE = 8.815674
CURRENT_BEST_TEST_P99 = 50.084304
CURRENT_BEST_TEST_MAX = 73.102839

TAIL_PAIRS = (
    (45.0, "regression_l1"),
    (50.0, "regression_l1"),
)
PROBABILITY_CUTOFFS = (0.30, 0.35, 0.40)
BASE_PREDICTION_CUTOFFS = (23.0, 25.0, 27.0, 30.0)
PRESSURE_GATES = (
    ("orders_per_pack_station", 0.85),
    ("orders_per_pack_station", 0.88),
    ("orders_per_pack_station", 0.90),
    ("orders_per_pack_station", 0.92),
    ("orders_per_pack_station", 0.95),
)
ALPHAS = (0.07, 0.10, 0.13)
WEIGHT_MODES = ("hard", "probability")
LAYOUT_CANDIDATE_LIMIT = 12


def pressure_thresholds(features: pd.DataFrame) -> dict[tuple[str, float], float]:
    thresholds: dict[tuple[str, float], float] = {}
    for feature, q in PRESSURE_GATES:
        if feature not in features.columns:
            raise ValueError(f"Missing pressure feature: {feature}")
        thresholds[(feature, q)] = float(features[feature].quantile(q))
    return thresholds


def gate_mask(
    features: pd.DataFrame,
    base_prediction: np.ndarray,
    probability: np.ndarray,
    probability_cutoff: float,
    base_cutoff: float,
    pressure_feature: str,
    pressure_threshold: float,
) -> np.ndarray:
    return (
        (probability >= probability_cutoff)
        & (base_prediction >= base_cutoff)
        & (features[pressure_feature].to_numpy(dtype=float) >= pressure_threshold)
    )


def apply_correction(
    base_prediction: np.ndarray,
    tail_probability: np.ndarray,
    tail_prediction: np.ndarray,
    mask: np.ndarray,
    alpha: float,
    weight_mode: str,
) -> np.ndarray:
    if weight_mode == "hard":
        weight = mask.astype(float)
    elif weight_mode == "probability":
        weight = mask.astype(float) * tail_probability
    else:
        raise ValueError(f"Unsupported weight_mode: {weight_mode}")
    correction = alpha * weight * np.maximum(0, tail_prediction - base_prediction)
    return np.maximum(base_prediction + correction, 0)


def build_candidate_rows(
    y: np.ndarray,
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    base_prediction: np.ndarray,
    base_test_prediction: np.ndarray,
    classifiers: dict[float, Any],
    regressors: dict[tuple[float, str], Any],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    rows: list[dict[str, Any]] = []
    test_predictions: dict[str, np.ndarray] = {}
    thresholds = pressure_thresholds(train_features)
    tail50 = y >= 50
    low5 = y < 5

    base_metrics = metric_block(y, base_prediction, base_prediction)
    base_test_metrics = test_prediction_block(base_test_prediction, base_test_prediction)
    rows.append(
        {
            "candidate": "base_exp009",
            "threshold": None,
            "objective": "base",
            "probability_cutoff": None,
            "base_cutoff": None,
            "pressure_feature": None,
            "pressure_quantile": None,
            "pressure_threshold": None,
            "alpha": 0.0,
            "weight_mode": "base",
            "scenario_mae": base_metrics["mae"],
            "scenario_delta_vs_base": 0.0,
            "scenario_delta_vs_exp012": base_metrics["mae"] - CURRENT_BEST_SCENARIO_MAE,
            "scenario_tail50_delta": 0.0,
            "scenario_low5_delta": 0.0,
            "scenario_selected_rate": 0.0,
            "scenario_tail50_selected_rate": 0.0,
            "scenario_low5_selected_rate": 0.0,
            "test_selected_rate": 0.0,
            "layout_mae": None,
            "layout_delta_vs_base": None,
            "layout_delta_vs_exp012": None,
            "layout_selected_rate": None,
            "layout_tail50_delta": None,
            "layout_low5_delta": None,
            **base_test_metrics,
            "write_submission_candidate": False,
        }
    )

    for threshold, objective in TAIL_PAIRS:
        classifier = classifiers[threshold]
        regressor = regressors[(threshold, objective)]
        if classifier.test is None or regressor.test is None:
            raise ValueError("Scenario predictions must include test predictions")

        for probability_cutoff in PROBABILITY_CUTOFFS:
            for base_cutoff in BASE_PREDICTION_CUTOFFS:
                for pressure_feature, pressure_quantile in PRESSURE_GATES:
                    pressure_threshold = thresholds[(pressure_feature, pressure_quantile)]
                    train_mask = gate_mask(
                        features=train_features,
                        base_prediction=base_prediction,
                        probability=classifier.oof,
                        probability_cutoff=probability_cutoff,
                        base_cutoff=base_cutoff,
                        pressure_feature=pressure_feature,
                        pressure_threshold=pressure_threshold,
                    )
                    test_mask = gate_mask(
                        features=test_features,
                        base_prediction=base_test_prediction,
                        probability=classifier.test,
                        probability_cutoff=probability_cutoff,
                        base_cutoff=base_cutoff,
                        pressure_feature=pressure_feature,
                        pressure_threshold=pressure_threshold,
                    )
                    if train_mask.sum() == 0 or test_mask.sum() == 0:
                        continue

                    for alpha in ALPHAS:
                        for weight_mode in WEIGHT_MODES:
                            prediction = apply_correction(
                                base_prediction=base_prediction,
                                tail_probability=classifier.oof,
                                tail_prediction=regressor.oof,
                                mask=train_mask,
                                alpha=alpha,
                                weight_mode=weight_mode,
                            )
                            test_prediction = apply_correction(
                                base_prediction=base_test_prediction,
                                tail_probability=classifier.test,
                                tail_prediction=regressor.test,
                                mask=test_mask,
                                alpha=alpha,
                                weight_mode=weight_mode,
                            )
                            metrics = metric_block(y, prediction, base_prediction)
                            test_metrics = test_prediction_block(test_prediction, base_test_prediction)
                            candidate = (
                                f"tau{threshold:g}_{objective}_"
                                f"p{probability_cutoff:.2f}_b{base_cutoff:g}_"
                                f"{pressure_feature}q{int(pressure_quantile * 100)}_"
                                f"a{alpha:.2f}_{weight_mode}"
                            )
                            test_predictions[candidate] = test_prediction
                            rows.append(
                                {
                                    "candidate": candidate,
                                    "threshold": threshold,
                                    "objective": objective,
                                    "probability_cutoff": probability_cutoff,
                                    "base_cutoff": base_cutoff,
                                    "pressure_feature": pressure_feature,
                                    "pressure_quantile": pressure_quantile,
                                    "pressure_threshold": pressure_threshold,
                                    "alpha": alpha,
                                    "weight_mode": weight_mode,
                                    "scenario_mae": metrics["mae"],
                                    "scenario_delta_vs_base": metrics["delta_vs_base"],
                                    "scenario_delta_vs_exp012": metrics["mae"] - CURRENT_BEST_SCENARIO_MAE,
                                    "scenario_tail50_delta": metrics["tail50_delta"],
                                    "scenario_low5_delta": metrics["low5_delta"],
                                    "scenario_selected_rate": float(train_mask.mean()),
                                    "scenario_tail50_selected_rate": float(train_mask[tail50].mean()),
                                    "scenario_low5_selected_rate": float(train_mask[low5].mean()),
                                    "test_selected_rate": float(test_mask.mean()),
                                    "layout_mae": None,
                                    "layout_delta_vs_base": None,
                                    "layout_delta_vs_exp012": None,
                                    "layout_selected_rate": None,
                                    "layout_tail50_delta": None,
                                    "layout_low5_delta": None,
                                    **test_metrics,
                                    "write_submission_candidate": False,
                                }
                            )

    return rows, test_predictions


def select_for_layout(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in summary_rows
        if row["candidate"] != "base_exp009"
        and row["scenario_delta_vs_exp012"] < 0.0
        and 0.02 <= row["test_selected_rate"] <= 0.12
        and row["test_p99"] <= 56.0
        and row["test_max"] <= 90.0
    ]
    if not candidates:
        candidates = [
            row
            for row in summary_rows
            if row["candidate"] != "base_exp009"
            and 0.02 <= row["test_selected_rate"] <= 0.12
            and row["test_p99"] <= 56.0
            and row["test_max"] <= 90.0
        ]
    candidates.sort(
        key=lambda row: (
            row["scenario_mae"],
            abs(row["test_selected_rate"] - 0.07454),
            row["test_p99"],
        )
    )
    return candidates[:LAYOUT_CANDIDATE_LIMIT]


def attach_layout_metrics(
    summary_rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    y: np.ndarray,
    features: pd.DataFrame,
    base_prediction: np.ndarray,
    classifiers: dict[float, Any],
    regressors: dict[tuple[float, str], Any],
) -> None:
    row_by_name = {row["candidate"]: row for row in summary_rows}
    base_metrics = metric_block(y, base_prediction, base_prediction)
    row_by_name["base_exp009"]["layout_mae"] = base_metrics["mae"]
    row_by_name["base_exp009"]["layout_delta_vs_base"] = 0.0
    row_by_name["base_exp009"]["layout_delta_vs_exp012"] = base_metrics["mae"] - CURRENT_BEST_LAYOUT_STRESS_MAE
    row_by_name["base_exp009"]["layout_selected_rate"] = 0.0
    row_by_name["base_exp009"]["layout_tail50_delta"] = 0.0
    row_by_name["base_exp009"]["layout_low5_delta"] = 0.0

    thresholds = pressure_thresholds(features)
    for selected in selected_rows:
        threshold = float(selected["threshold"])
        objective = str(selected["objective"])
        pressure_feature = str(selected["pressure_feature"])
        pressure_quantile = float(selected["pressure_quantile"])
        classifier = classifiers[threshold]
        regressor = regressors[(threshold, objective)]
        mask = gate_mask(
            features=features,
            base_prediction=base_prediction,
            probability=classifier.oof,
            probability_cutoff=float(selected["probability_cutoff"]),
            base_cutoff=float(selected["base_cutoff"]),
            pressure_feature=pressure_feature,
            pressure_threshold=thresholds[(pressure_feature, pressure_quantile)],
        )
        prediction = apply_correction(
            base_prediction=base_prediction,
            tail_probability=classifier.oof,
            tail_prediction=regressor.oof,
            mask=mask,
            alpha=float(selected["alpha"]),
            weight_mode=str(selected["weight_mode"]),
        )
        metrics = metric_block(y, prediction, base_prediction)
        row = row_by_name[selected["candidate"]]
        row["layout_mae"] = metrics["mae"]
        row["layout_delta_vs_base"] = metrics["delta_vs_base"]
        row["layout_delta_vs_exp012"] = metrics["mae"] - CURRENT_BEST_LAYOUT_STRESS_MAE
        row["layout_selected_rate"] = float(mask.mean())
        row["layout_tail50_delta"] = metrics["tail50_delta"]
        row["layout_low5_delta"] = metrics["low5_delta"]


def choose_candidate(summary_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        row
        for row in summary_rows
        if row["candidate"] != "base_exp009"
        and row["layout_delta_vs_exp012"] is not None
        and row["scenario_delta_vs_exp012"] < -0.001
        and row["layout_delta_vs_exp012"] <= 0.0
        and 0.02 <= row["test_selected_rate"] <= 0.11
        and row["scenario_low5_delta"] <= 0.14
        and row["test_p99"] <= 56.0
        and row["test_max"] <= 90.0
    ]
    if not candidates:
        return None
    candidates.sort(
        key=lambda row: (
            row["scenario_mae"],
            row["layout_mae"],
            abs(row["test_selected_rate"] - 0.07454),
        )
    )
    return candidates[0]


def write_submission(
    test: pd.DataFrame,
    sample_submission: pd.DataFrame,
    prediction: np.ndarray,
) -> None:
    if not sample_submission["ID"].equals(test["ID"]):
        raise ValueError("sample_submission IDs do not match test IDs")
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    submission = sample_submission.copy()
    submission[TARGET] = np.maximum(prediction, 0)
    submission.to_csv(SUBMISSION_PATH, index=False, encoding="utf-8")


def write_outputs(
    summary_rows: list[dict[str, Any]],
    fold_results: list[FoldResult],
    selected_rows: list[dict[str, Any]],
    chosen_candidate: dict[str, Any] | None,
    wrote_submission: bool,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": EXPERIMENT_NAME,
        "base_model": BASE_MODEL_NAME,
        "current_best_model": CURRENT_BEST_MODEL,
        "current_best_public": CURRENT_BEST_PUBLIC,
        "current_best_scenario_mae": CURRENT_BEST_SCENARIO_MAE,
        "current_best_layout_stress_mae": CURRENT_BEST_LAYOUT_STRESS_MAE,
        "tail_pairs": TAIL_PAIRS,
        "probability_cutoffs": PROBABILITY_CUTOFFS,
        "base_prediction_cutoffs": BASE_PREDICTION_CUTOFFS,
        "pressure_gates": PRESSURE_GATES,
        "alphas": ALPHAS,
        "weight_modes": WEIGHT_MODES,
        "selected_layout_candidates": [row["candidate"] for row in selected_rows],
        "chosen_candidate": chosen_candidate,
        "wrote_submission": wrote_submission,
        "submission_path": str(SUBMISSION_PATH.relative_to(PROJECT_ROOT)) if wrote_submission else None,
        "wrote_root_submission": False,
        "environment": package_versions(),
        "summary": summary_rows,
        "folds": [asdict(result) for result in fold_results],
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")

    top_rows = sorted(
        [row for row in summary_rows if row["candidate"] != "base_exp009"],
        key=lambda row: row["scenario_mae"],
    )[:20]
    layout_rows = sorted(
        [
            row
            for row in summary_rows
            if row["candidate"] != "base_exp009" and row["layout_delta_vs_exp012"] is not None
        ],
        key=lambda row: row["scenario_mae"],
    )

    lines = [
        "# EXP-013 Refined Selective Tail Gate Summary",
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
        "| candidate | scenario_mae | delta_vs_exp012 | selected | low5_delta | test_selected | test_p99 | layout_delta_vs_exp012 |",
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
            f"{row['scenario_selected_rate']:.4f} | "
            f"{row['scenario_low5_delta']:.6f} | "
            f"{row['test_selected_rate']:.4f} | "
            f"{row['test_p99']:.6f} | "
            f"{layout_delta_text} |"
        )

    lines.extend(
        [
            "",
            "## Layout-Stressed Candidates",
            "",
            "| candidate | scenario_delta_vs_exp012 | layout_delta_vs_exp012 | selected | test_selected | test_p99 | test_max |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in layout_rows:
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_delta_vs_exp012']:.6f} | "
            f"{row['layout_delta_vs_exp012']:.6f} | "
            f"{row['scenario_selected_rate']:.4f} | "
            f"{row['test_selected_rate']:.4f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} |"
        )

    lines.extend(["", "## Decision Notes", ""])
    if chosen_candidate:
        lines.append("- A refined candidate passed the local/layout gate and was written as an EXP-013 submission candidate.")
    else:
        lines.append("- No refined candidate passed the local/layout gate. Keep EXP-012 as the active submission.")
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

    base_scenario_prediction = np.maximum(load_base_oof(train), 0)
    base_test_prediction = np.maximum(load_base_test(test), 0)
    scenario_base_mae = mae(y, base_scenario_prediction)
    if abs(scenario_base_mae - BASE_SCENARIO_MAE) > 0.001:
        raise ValueError(f"Base scenario MAE drifted: {scenario_base_mae:.6f}")

    fold_results: list[FoldResult] = []
    scenario_folds = build_scenario_folds(train)
    layout_folds = build_layout_folds(train)
    thresholds = tuple(sorted({threshold for threshold, _ in TAIL_PAIRS}))

    print("Training scenario tail classifiers", flush=True)
    scenario_classifiers = train_tail_classifiers(
        y=y,
        features=x_train,
        test_features=x_test,
        folds=scenario_folds,
        thresholds=thresholds,
        split_name="scenario_group_kfold",
        fold_results=fold_results,
    )
    print("Training scenario tail regressors", flush=True)
    scenario_regressors = train_tail_regressors(
        y=y,
        features=x_train,
        test_features=x_test,
        folds=scenario_folds,
        pairs=TAIL_PAIRS,
        split_name="scenario_group_kfold",
        fold_results=fold_results,
    )
    summary_rows, test_predictions = build_candidate_rows(
        y=y,
        train_features=x_train,
        test_features=x_test,
        base_prediction=base_scenario_prediction,
        base_test_prediction=base_test_prediction,
        classifiers=scenario_classifiers,
        regressors=scenario_regressors,
    )

    selected_rows = select_for_layout(summary_rows)
    selected_pairs = tuple(sorted({(float(row["threshold"]), str(row["objective"])) for row in selected_rows}))
    selected_thresholds = tuple(sorted({threshold for threshold, _ in selected_pairs}))
    print(
        "Selected for layout stress: "
        + ", ".join(row["candidate"] for row in selected_rows),
        flush=True,
    )

    print("Training layout single-seed base", flush=True)
    base_layout_prediction = train_base_single_seed(
        y=y,
        features=x_train,
        folds=layout_folds,
        split_name="layout_group_holdout",
        fold_results=fold_results,
    )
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
        selected_rows=selected_rows,
        y=y,
        features=x_train,
        base_prediction=base_layout_prediction,
        classifiers=layout_classifiers,
        regressors=layout_regressors,
    )

    chosen_candidate = choose_candidate(summary_rows)
    wrote_submission = chosen_candidate is not None
    if chosen_candidate:
        chosen_candidate["write_submission_candidate"] = True
        write_submission(
            test=test,
            sample_submission=sample_submission,
            prediction=test_predictions[chosen_candidate["candidate"]],
        )

    write_outputs(
        summary_rows=summary_rows,
        fold_results=fold_results,
        selected_rows=selected_rows,
        chosen_candidate=chosen_candidate,
        wrote_submission=wrote_submission,
    )

    best_scenario = min(
        [row for row in summary_rows if row["candidate"] != "base_exp009"],
        key=lambda row: row["scenario_mae"],
    )
    print("", flush=True)
    print(f"EXP-009 base scenario MAE: {scenario_base_mae:.6f}", flush=True)
    print(f"Current EXP-012 scenario MAE: {CURRENT_BEST_SCENARIO_MAE:.6f}", flush=True)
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
