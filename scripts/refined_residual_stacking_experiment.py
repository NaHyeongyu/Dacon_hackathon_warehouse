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
    BASE_MODEL,
    EXP014_SUBMISSION_PATH,
    EXP014_SPEC_NAME,
    EXP014_SHRINKAGE,
    EXP014_CAP,
    COMPACT_COLUMNS,
    RESIDUAL_SEED,
    ResidualFoldResult,
    ResidualSpec,
    apply_residual_correction,
    build_exp014_predictions,
    build_meta_features,
    quantiles,
    train_residual_model,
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
from src.modeling import mae, package_versions  # noqa: E402
from src.paths import SUBMISSION_DIR  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
SUMMARY_CSV = REPORT_DIR / "refined_residual_stacking_summary.csv"
SUMMARY_JSON = REPORT_DIR / "refined_residual_stacking_summary.json"
SUMMARY_MD = REPORT_DIR / "refined_residual_stacking_summary.md"
SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp016_refined_residual_stacking.csv"
CURRENT_BEST_SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp015_residual_stacking.csv"

EXPERIMENT_NAME = "EXP-016"
CURRENT_BEST_MODEL = "EXP-015 residual stacking"
CURRENT_BEST_PUBLIC = 10.2106043199
EXP014_SCENARIO_MAE = 8.773926
EXP014_LAYOUT_STRESS_MAE = 8.810715
EXP015_SCENARIO_MAE = 8.752667
EXP015_LAYOUT_STRESS_MAE = 8.785220
EXP015_CANDIDATE = "compact_l1_a0.75_cap8_16"

REFINED_SPEC = ResidualSpec(
    name="compact_l1",
    feature_set="compact",
    objective="regression_l1",
    num_leaves=31,
    min_child_samples=120,
    learning_rate=0.04,
    n_estimators=450,
)

ALPHAS = (
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    1.00,
    1.05,
    1.10,
    1.15,
    1.20,
)
CAP_PAIRS = (
    (2.0, 4.0),
    (3.0, 6.0),
    (4.0, 8.0),
    (5.0, 10.0),
    (6.0, 12.0),
    (7.0, 14.0),
    (8.0, 16.0),
    (10.0, 20.0),
    (12.0, 24.0),
)
LAYOUT_CANDIDATE_LIMIT = 18


def candidate_name(alpha: float, cap_neg: float, cap_pos: float) -> str:
    return f"{REFINED_SPEC.name}_a{alpha:.2f}_cap{cap_neg:.0f}_{cap_pos:.0f}"


def summarize_candidate(
    y: np.ndarray,
    prediction: np.ndarray,
    base_prediction: np.ndarray,
    test_prediction: np.ndarray,
    base_test_prediction: np.ndarray,
    alpha: float,
    cap_neg: float,
    cap_pos: float,
) -> dict[str, Any]:
    metrics = metric_block(y, prediction, base_prediction)
    test_metrics = test_prediction_block(test_prediction, base_test_prediction)
    correction = prediction - base_prediction
    test_correction = test_prediction - base_test_prediction
    return {
        "candidate": candidate_name(alpha, cap_neg, cap_pos),
        "alpha": alpha,
        "cap_neg": cap_neg,
        "cap_pos": cap_pos,
        "scenario_mae": metrics["mae"],
        "scenario_delta_vs_exp014": metrics["mae"] - EXP014_SCENARIO_MAE,
        "scenario_delta_vs_exp015": metrics["mae"] - EXP015_SCENARIO_MAE,
        "scenario_tail50_delta_vs_exp014": metrics["tail50_delta"],
        "scenario_low5_delta_vs_exp014": metrics["low5_delta"],
        "scenario_correction_mean_vs_exp014": float(np.mean(correction)),
        "scenario_correction_p95_vs_exp014": float(np.quantile(correction, 0.95)),
        "scenario_correction_p99_vs_exp014": float(np.quantile(correction, 0.99)),
        "layout_mae": None,
        "layout_delta_vs_exp014": None,
        "layout_delta_vs_exp015": None,
        "layout_tail50_delta_vs_exp014": None,
        "layout_low5_delta_vs_exp014": None,
        **test_metrics,
        "test_correction_mean_vs_exp014": float(np.mean(test_correction)),
        "test_correction_p95_vs_exp014": float(np.quantile(test_correction, 0.95)),
        "test_correction_p99_vs_exp014": float(np.quantile(test_correction, 0.99)),
        "write_submission_candidate": False,
    }


def build_candidate_rows(
    y: np.ndarray,
    train: pd.DataFrame,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    base_prediction: np.ndarray,
    base_test_prediction: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], list[ResidualFoldResult]]:
    scenario_folds = build_scenario_folds(train)
    train_meta, meta_cols = build_meta_features(x_train, base_prediction, REFINED_SPEC.feature_set)
    test_meta, test_cols = build_meta_features(
        x_test,
        base_test_prediction,
        REFINED_SPEC.feature_set,
        feature_columns=meta_cols,
    )
    if meta_cols != test_cols:
        raise ValueError("Meta columns are not aligned")

    residual_target = y - base_prediction
    residual_oof, residual_test, fold_results = train_residual_model(
        residual_target=residual_target,
        train_meta=train_meta,
        folds=scenario_folds,
        spec=REFINED_SPEC,
        split_name="scenario_group_kfold",
        test_meta=test_meta,
    )
    if residual_test is None:
        raise ValueError("Residual model did not produce test predictions")

    rows: list[dict[str, Any]] = []
    test_predictions: dict[str, np.ndarray] = {}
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
            row = summarize_candidate(
                y=y,
                prediction=prediction,
                base_prediction=base_prediction,
                test_prediction=test_prediction,
                base_test_prediction=base_test_prediction,
                alpha=alpha,
                cap_neg=cap_neg,
                cap_pos=cap_pos,
            )
            rows.append(row)
            test_predictions[row["candidate"]] = test_prediction

    return rows, test_predictions, fold_results


def select_for_layout(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in rows
        if row["scenario_delta_vs_exp015"] <= 0.001
        and row["test_p99"] <= 62.0
        and row["test_max"] <= 96.0
        and row["scenario_low5_delta_vs_exp014"] <= 0.03
        and abs(row["test_correction_mean_vs_exp014"]) <= 0.35
    ]
    candidates.sort(key=lambda row: (row["scenario_mae"], row["test_p99"], row["test_max"]))
    return candidates[:LAYOUT_CANDIDATE_LIMIT]


def attach_layout_metrics(
    rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    y: np.ndarray,
    train: pd.DataFrame,
    x_train: pd.DataFrame,
    base_layout_prediction: np.ndarray,
) -> list[ResidualFoldResult]:
    layout_folds = build_layout_folds(train)
    layout_meta, _ = build_meta_features(x_train, base_layout_prediction, REFINED_SPEC.feature_set)
    residual_target = y - base_layout_prediction
    residual_oof, _, fold_results = train_residual_model(
        residual_target=residual_target,
        train_meta=layout_meta,
        folds=layout_folds,
        spec=REFINED_SPEC,
        split_name="layout_group_holdout",
        test_meta=None,
    )

    row_by_name = {row["candidate"]: row for row in rows}
    for row in selected_rows:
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
        target_row["layout_delta_vs_exp014"] = metrics["mae"] - EXP014_LAYOUT_STRESS_MAE
        target_row["layout_delta_vs_exp015"] = metrics["mae"] - EXP015_LAYOUT_STRESS_MAE
        target_row["layout_tail50_delta_vs_exp014"] = metrics["tail50_delta"]
        target_row["layout_low5_delta_vs_exp014"] = metrics["low5_delta"]

    return fold_results


def choose_candidate(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        row
        for row in rows
        if row["layout_delta_vs_exp015"] is not None
        and row["scenario_delta_vs_exp015"] <= -0.001
        and row["layout_delta_vs_exp015"] <= 0.001
        and row["test_p99"] <= 62.0
        and row["test_max"] <= 96.0
        and row["scenario_low5_delta_vs_exp014"] <= 0.02
        and abs(row["test_correction_mean_vs_exp014"]) <= 0.30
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


def verify_current_best(test: pd.DataFrame, candidate_prediction: np.ndarray) -> None:
    if not CURRENT_BEST_SUBMISSION_PATH.exists():
        return
    submission = pd.read_csv(CURRENT_BEST_SUBMISSION_PATH)
    if not submission["ID"].equals(test["ID"]):
        raise ValueError("EXP-015 submission IDs do not match test IDs")
    current = submission[TARGET].to_numpy(dtype=float)
    max_diff = float(np.max(np.abs(current - candidate_prediction)))
    if max_diff > 1e-8:
        raise ValueError(f"Rebuilt EXP-015 candidate drifted: max_diff={max_diff:.12f}")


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
        "current_best_model": CURRENT_BEST_MODEL,
        "current_best_public": CURRENT_BEST_PUBLIC,
        "exp014_spec_name": EXP014_SPEC_NAME,
        "exp014_shrinkage": EXP014_SHRINKAGE,
        "exp014_cap": EXP014_CAP,
        "exp015_candidate": EXP015_CANDIDATE,
        "residual_seed": RESIDUAL_SEED,
        "compact_columns": COMPACT_COLUMNS,
        "residual_spec": asdict(REFINED_SPEC),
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

    top_rows = sorted(rows, key=lambda row: row["scenario_mae"])[:25]
    layout_rows = sorted(
        [row for row in rows if row["layout_delta_vs_exp015"] is not None],
        key=lambda row: row["scenario_mae"],
    )

    lines = [
        "# EXP-016 Refined Residual Stacking Summary",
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
        "| candidate | scenario_mae | delta_vs_exp015 | low5_delta_vs_exp014 | test_mean_corr | test_p99_corr | test_p99 | test_max | layout_delta_vs_exp015 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in top_rows:
        layout_delta = row["layout_delta_vs_exp015"]
        layout_delta_text = f"{layout_delta:.6f}" if layout_delta is not None else ""
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_mae']:.6f} | "
            f"{row['scenario_delta_vs_exp015']:.6f} | "
            f"{row['scenario_low5_delta_vs_exp014']:.6f} | "
            f"{row['test_correction_mean_vs_exp014']:.6f} | "
            f"{row['test_correction_p99_vs_exp014']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} | "
            f"{layout_delta_text} |"
        )

    lines.extend(
        [
            "",
            "## Layout-Stressed Candidates",
            "",
            "| candidate | scenario_delta_vs_exp015 | layout_delta_vs_exp015 | test_p99 | test_max |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in layout_rows:
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_delta_vs_exp015']:.6f} | "
            f"{row['layout_delta_vs_exp015']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} |"
        )

    lines.extend(["", "## Decision Notes", ""])
    if chosen_candidate:
        lines.append("- A stronger residual stacking candidate passed the local/layout gate and was written as an EXP-016 submission candidate.")
    else:
        lines.append("- No stronger candidate passed the local/layout gate. Keep EXP-015 as the active submission.")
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

    fold_results: list[ResidualFoldResult | FoldResult] = []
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

    print("Training refined compact_l1 residual model", flush=True)
    rows, test_predictions, scenario_residual_folds = build_candidate_rows(
        y=y,
        train=train,
        x_train=x_train,
        x_test=x_test,
        base_prediction=exp014_oof,
        base_test_prediction=exp014_test,
    )
    fold_results.extend(scenario_residual_folds)
    verify_current_best(test, test_predictions[EXP015_CANDIDATE])

    selected_rows = select_for_layout(rows)
    print(
        "Selected for layout stress: "
        + ", ".join(row["candidate"] for row in selected_rows),
        flush=True,
    )
    layout_residual_folds = attach_layout_metrics(
        rows=rows,
        selected_rows=selected_rows,
        y=y,
        train=train,
        x_train=x_train,
        base_layout_prediction=exp014_layout,
    )
    fold_results.extend(layout_residual_folds)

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

    best_scenario = min(rows, key=lambda row: row["scenario_mae"])
    print("", flush=True)
    print(f"Current best EXP-015 scenario MAE: {EXP015_SCENARIO_MAE:.6f}", flush=True)
    print(
        f"Best scenario candidate: {best_scenario['candidate']} "
        f"mae={best_scenario['scenario_mae']:.6f}, "
        f"delta_vs_exp015={best_scenario['scenario_delta_vs_exp015']:.6f}",
        flush=True,
    )
    if chosen_candidate:
        print(
            f"Submission candidate: {chosen_candidate['candidate']} "
            f"scenario_delta_vs_exp015={chosen_candidate['scenario_delta_vs_exp015']:.6f}, "
            f"layout_delta_vs_exp015={chosen_candidate['layout_delta_vs_exp015']:.6f}",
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
