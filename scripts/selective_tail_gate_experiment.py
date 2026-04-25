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
    BASE_PUBLIC_SCORE,
    BASE_SCENARIO_MAE,
    FoldResult,
    build_features,
    build_layout_folds,
    build_scenario_folds,
    load_base_oof,
    load_base_test,
    metric_block,
    quantiles,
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
SUMMARY_CSV = REPORT_DIR / "selective_tail_gate_summary.csv"
SUMMARY_JSON = REPORT_DIR / "selective_tail_gate_summary.json"
SUMMARY_MD = REPORT_DIR / "selective_tail_gate_summary.md"
SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp012_selective_tail_gate.csv"
ROOT_SUBMISSION_PATH = PROJECT_ROOT / "submission.csv"

EXPERIMENT_NAME = "EXP-012"
TAIL_PAIRS = (
    (60.0, "regression_l1"),
    (50.0, "regression_l1"),
    (45.0, "regression_l1"),
    (60.0, "quantile_q60"),
)
PROBABILITY_CUTOFFS = (0.25, 0.35, 0.45, 0.55)
BASE_PREDICTION_CUTOFFS = (25.0, 30.0, 35.0)
PRESSURE_GATES = (
    (None, None),
    ("orders_per_pack_station", 0.80),
    ("orders_per_pack_station", 0.90),
    ("orders_per_pack_station", 0.95),
    ("pack_pressure", 0.80),
    ("pack_pressure", 0.90),
    ("pack_pressure", 0.95),
    ("loading_dock_util", 0.80),
    ("loading_dock_util", 0.90),
    ("loading_dock_util", 0.95),
)
ALPHAS = (0.05, 0.10, 0.20)
WEIGHT_MODES = ("hard", "probability")
LAYOUT_CANDIDATE_LIMIT = 10


def pressure_thresholds(features: pd.DataFrame) -> dict[tuple[str | None, float | None], float | None]:
    thresholds: dict[tuple[str | None, float | None], float | None] = {(None, None): None}
    for feature, q in PRESSURE_GATES:
        if feature is None or q is None:
            continue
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
    pressure_feature: str | None,
    pressure_threshold: float | None,
) -> np.ndarray:
    mask = (probability >= probability_cutoff) & (base_prediction >= base_cutoff)
    if pressure_feature is not None:
        if pressure_threshold is None:
            raise ValueError("pressure_threshold is required when pressure_feature is set")
        mask &= features[pressure_feature].to_numpy(dtype=float) >= pressure_threshold
    return mask


def apply_selective_correction(
    base_prediction: np.ndarray,
    tail_probability: np.ndarray,
    tail_prediction: np.ndarray,
    mask: np.ndarray,
    alpha: float,
    weight_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    raw_gap = np.maximum(0, tail_prediction - base_prediction)
    if weight_mode == "hard":
        weight = mask.astype(float)
    elif weight_mode == "probability":
        weight = mask.astype(float) * tail_probability
    else:
        raise ValueError(f"Unsupported weight_mode: {weight_mode}")
    correction = alpha * weight * raw_gap
    prediction = np.maximum(base_prediction + correction, 0)
    return prediction, correction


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

    base_metrics = metric_block(y, base_prediction, base_prediction)
    base_test_metrics = test_prediction_block(base_test_prediction, base_test_prediction)
    rows.append(
        {
            "candidate": "base_exp009",
            "threshold": None,
            "objective": "base",
            "alpha": 0.0,
            "weight_mode": "base",
            "probability_cutoff": None,
            "base_cutoff": None,
            "pressure_feature": None,
            "pressure_quantile": None,
            "pressure_threshold": None,
            "scenario_mae": base_metrics["mae"],
            "scenario_delta": 0.0,
            "scenario_bias": base_metrics["bias_pred_minus_true"],
            "scenario_tail50_delta": 0.0,
            "scenario_tail60_delta": 0.0,
            "scenario_low5_delta": 0.0,
            "scenario_selected_rate": 0.0,
            "scenario_tail50_selected_rate": 0.0,
            "scenario_low5_selected_rate": 0.0,
            "scenario_correction_mean": 0.0,
            "scenario_correction_p95": 0.0,
            "scenario_correction_p99": 0.0,
            "scenario_pred_p99": base_metrics["pred_p99"],
            "scenario_pred_max": base_metrics["pred_max"],
            "layout_mae": None,
            "layout_delta": None,
            "layout_tail50_delta": None,
            "layout_low5_delta": None,
            "layout_selected_rate": None,
            **base_test_metrics,
            "test_selected_rate": 0.0,
            "write_submission_candidate": False,
        }
    )

    tail50 = y >= 50
    low5 = y < 5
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
                    if train_mask.sum() == 0:
                        continue

                    for alpha in ALPHAS:
                        for weight_mode in WEIGHT_MODES:
                            prediction, correction = apply_selective_correction(
                                base_prediction=base_prediction,
                                tail_probability=classifier.oof,
                                tail_prediction=regressor.oof,
                                mask=train_mask,
                                alpha=alpha,
                                weight_mode=weight_mode,
                            )
                            test_prediction, _ = apply_selective_correction(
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
                                f"{pressure_feature or 'nopress'}"
                                f"{'' if pressure_quantile is None else f'q{int(pressure_quantile * 100)}'}_"
                                f"a{alpha:.2f}_{weight_mode}"
                            )
                            test_predictions[candidate] = test_prediction
                            rows.append(
                                {
                                    "candidate": candidate,
                                    "threshold": threshold,
                                    "objective": objective,
                                    "alpha": alpha,
                                    "weight_mode": weight_mode,
                                    "probability_cutoff": probability_cutoff,
                                    "base_cutoff": base_cutoff,
                                    "pressure_feature": pressure_feature,
                                    "pressure_quantile": pressure_quantile,
                                    "pressure_threshold": pressure_threshold,
                                    "scenario_mae": metrics["mae"],
                                    "scenario_delta": metrics["delta_vs_base"],
                                    "scenario_bias": metrics["bias_pred_minus_true"],
                                    "scenario_tail50_delta": metrics["tail50_delta"],
                                    "scenario_tail60_delta": metrics["tail60_delta"],
                                    "scenario_low5_delta": metrics["low5_delta"],
                                    "scenario_selected_rate": float(train_mask.mean()),
                                    "scenario_tail50_selected_rate": float(train_mask[tail50].mean()),
                                    "scenario_low5_selected_rate": float(train_mask[low5].mean()),
                                    "scenario_correction_mean": metrics["correction_mean"],
                                    "scenario_correction_p95": metrics["correction_p95"],
                                    "scenario_correction_p99": metrics["correction_p99"],
                                    "scenario_pred_p99": metrics["pred_p99"],
                                    "scenario_pred_max": metrics["pred_max"],
                                    "layout_mae": None,
                                    "layout_delta": None,
                                    "layout_tail50_delta": None,
                                    "layout_low5_delta": None,
                                    "layout_selected_rate": None,
                                    **test_metrics,
                                    "test_selected_rate": float(test_mask.mean()),
                                    "write_submission_candidate": False,
                                }
                            )

    return rows, test_predictions


def select_for_layout(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in summary_rows
        if row["candidate"] != "base_exp009"
        and row["scenario_delta"] < 0.0
        and row["scenario_selected_rate"] <= 0.08
        and row["test_selected_rate"] <= 0.12
    ]
    if not candidates:
        candidates = [
            row
            for row in summary_rows
            if row["candidate"] != "base_exp009"
            and row["scenario_selected_rate"] <= 0.08
            and row["test_selected_rate"] <= 0.12
        ]
    candidates.sort(key=lambda row: (row["scenario_mae"], row["test_p99"], row["test_selected_rate"]))
    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[float, str]] = set()
    for row in candidates:
        key = (float(row["threshold"]), str(row["objective"]))
        if key not in seen_keys:
            selected.append(row)
            seen_keys.add(key)
        if len(selected) >= LAYOUT_CANDIDATE_LIMIT:
            break
    for row in candidates:
        if row not in selected:
            selected.append(row)
        if len(selected) >= LAYOUT_CANDIDATE_LIMIT:
            break
    return selected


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
    row_by_name["base_exp009"]["layout_delta"] = 0.0
    row_by_name["base_exp009"]["layout_tail50_delta"] = 0.0
    row_by_name["base_exp009"]["layout_low5_delta"] = 0.0
    row_by_name["base_exp009"]["layout_selected_rate"] = 0.0

    thresholds = pressure_thresholds(features)
    for selected in selected_rows:
        threshold = float(selected["threshold"])
        objective = str(selected["objective"])
        pressure_feature = selected["pressure_feature"]
        pressure_quantile = selected["pressure_quantile"]
        pressure_key = (
            None if pd.isna(pressure_feature) else pressure_feature,
            None if pd.isna(pressure_quantile) else float(pressure_quantile),
        )
        pressure_threshold = thresholds[pressure_key]
        classifier = classifiers[threshold]
        regressor = regressors[(threshold, objective)]
        mask = gate_mask(
            features=features,
            base_prediction=base_prediction,
            probability=classifier.oof,
            probability_cutoff=float(selected["probability_cutoff"]),
            base_cutoff=float(selected["base_cutoff"]),
            pressure_feature=pressure_key[0],
            pressure_threshold=pressure_threshold,
        )
        prediction, _ = apply_selective_correction(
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
        row["layout_delta"] = metrics["delta_vs_base"]
        row["layout_tail50_delta"] = metrics["tail50_delta"]
        row["layout_low5_delta"] = metrics["low5_delta"]
        row["layout_selected_rate"] = float(mask.mean())


def choose_candidate(summary_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        row
        for row in summary_rows
        if row["candidate"] != "base_exp009"
        and row["layout_delta"] is not None
        and row["scenario_delta"] < -0.002
        and row["layout_delta"] <= 0.0
        and row["scenario_selected_rate"] <= 0.06
        and 0.0 < row["test_selected_rate"] <= 0.10
        and row["scenario_low5_delta"] <= 0.13
        and row["test_p99"] <= 60.0
        and row["test_max"] <= 100.0
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda row: (row["scenario_mae"], row["layout_mae"], row["test_selected_rate"]))
    return candidates[0]


def write_submission(
    test: pd.DataFrame,
    sample_submission: pd.DataFrame,
    prediction: np.ndarray,
    write_root: bool,
) -> None:
    if not sample_submission["ID"].equals(test["ID"]):
        raise ValueError("sample_submission IDs do not match test IDs")
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    submission = sample_submission.copy()
    submission[TARGET] = np.maximum(prediction, 0)
    submission.to_csv(SUBMISSION_PATH, index=False, encoding="utf-8")
    if write_root:
        submission.to_csv(ROOT_SUBMISSION_PATH, index=False, encoding="utf-8")


def write_outputs(
    summary_rows: list[dict[str, Any]],
    fold_results: list[FoldResult],
    selected_rows: list[dict[str, Any]],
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
        "base_public_score": BASE_PUBLIC_SCORE,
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
        "wrote_root_submission": wrote_root,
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
            if row["candidate"] != "base_exp009" and row["layout_delta"] is not None
        ],
        key=lambda row: row["scenario_mae"],
    )
    base_row = next(row for row in summary_rows if row["candidate"] == "base_exp009")

    lines = [
        "# EXP-012 Selective Tail Gate Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        f"- base_model: `{BASE_MODEL_NAME}`",
        f"- base_scenario_mae: `{base_row['scenario_mae']:.6f}`",
        f"- layout_stress_base_mae_single_seed: `{base_row['layout_mae']:.6f}`",
        f"- chosen_candidate: `{chosen_candidate['candidate'] if chosen_candidate else None}`",
        f"- wrote_submission: `{wrote_submission}`",
        f"- wrote_root_submission: `{wrote_root}`",
        "",
        "## Top Scenario Candidates",
        "",
        "| candidate | scenario_mae | delta | selected | tail50_delta | low5_delta | test_selected | test_p99 | layout_delta |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in top_rows:
        layout_delta = row["layout_delta"]
        layout_delta_text = f"{layout_delta:.6f}" if layout_delta is not None else ""
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_mae']:.6f} | "
            f"{row['scenario_delta']:.6f} | "
            f"{row['scenario_selected_rate']:.4f} | "
            f"{row['scenario_tail50_delta']:.6f} | "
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
            "| candidate | scenario_delta | layout_delta | selected | layout_selected | tail50_delta | low5_delta | test_p99 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in layout_rows:
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_delta']:.6f} | "
            f"{row['layout_delta']:.6f} | "
            f"{row['scenario_selected_rate']:.4f} | "
            f"{row['layout_selected_rate']:.4f} | "
            f"{row['layout_tail50_delta']:.6f} | "
            f"{row['layout_low5_delta']:.6f} | "
            f"{row['test_p99']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Decision Notes",
            "",
        ]
    )
    if chosen_candidate:
        lines.append("- A candidate passed the conservative gate, so an EXP-012 submission file was written.")
    else:
        lines.append("- No candidate passed the conservative gate. Keep the current EXP-009 root `submission.csv`.")
    lines.append("- This is still a post-model correction experiment; root submission is not overwritten automatically.")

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
    selected_pairs = tuple(
        sorted({(float(row["threshold"]), str(row["objective"])) for row in selected_rows})
    )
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
    wrote_root = False
    if chosen_candidate:
        chosen_candidate["write_submission_candidate"] = True
        write_submission(
            test=test,
            sample_submission=sample_submission,
            prediction=test_predictions[chosen_candidate["candidate"]],
            write_root=wrote_root,
        )

    write_outputs(
        summary_rows=summary_rows,
        fold_results=fold_results,
        selected_rows=selected_rows,
        chosen_candidate=chosen_candidate,
        wrote_submission=wrote_submission,
        wrote_root=wrote_root,
    )

    best_scenario = min(
        [row for row in summary_rows if row["candidate"] != "base_exp009"],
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
