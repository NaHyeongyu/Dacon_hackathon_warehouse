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
    apply_residual_correction,
    build_exp014_predictions,
    build_meta_features,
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
SUMMARY_CSV = REPORT_DIR / "selective_aggressive_residual_booster_summary.csv"
SUMMARY_JSON = REPORT_DIR / "selective_aggressive_residual_booster_summary.json"
SUMMARY_MD = REPORT_DIR / "selective_aggressive_residual_booster_summary.md"
SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp018_selective_aggressive_residual_booster.csv"
CURRENT_BEST_SUBMISSION_PATH = SUBMISSION_DIR / "submission_exp016_refined_residual_stacking.csv"

EXPERIMENT_NAME = "EXP-018"
CURRENT_BEST_MODEL = "EXP-016 refined residual stacking"
CURRENT_BEST_PUBLIC = 10.2066342670
EXP016_SCENARIO_MAE = 8.750421
EXP016_LAYOUT_STRESS_MAE = 8.783284
EXP016_ALPHA = 1.10
EXP016_CAP_NEG = 12.0
EXP016_CAP_POS = 24.0

RESIDUAL_SPEC = ResidualSpec(
    name="compact_l1",
    feature_set="compact",
    objective="regression_l1",
    num_leaves=31,
    min_child_samples=120,
    learning_rate=0.04,
    n_estimators=450,
)

RESIDUAL_QUANTILES = (0.80, 0.85, 0.90, 0.95)
BASE_CUTOFFS = (30.0, 35.0, 40.0, 45.0)
PRESSURE_FEATURES = ("orders_per_pack_station", "pack_pressure", "loading_dock_util")
PRESSURE_QUANTILES = (0.75, 0.85, 0.90, 0.95)
TIME_CUTOFFS: tuple[int | None, ...] = (None, 12, 16, 20)
BETAS = (0.10, 0.20, 0.30, 0.50)
BOOSTER_CAPS = (2.0, 4.0, 6.0, 8.0)
LAYOUT_CANDIDATE_LIMIT = 28


def candidate_name(
    residual_quantile: float,
    base_cutoff: float,
    pressure_feature: str,
    pressure_quantile: float,
    time_cutoff: int | None,
    beta: float,
    booster_cap: float,
) -> str:
    time_label = "all" if time_cutoff is None else f"t{time_cutoff}"
    return (
        f"rq{int(residual_quantile * 100)}"
        f"_b{int(base_cutoff)}"
        f"_{pressure_feature}q{int(pressure_quantile * 100)}"
        f"_{time_label}"
        f"_bt{beta:.2f}"
        f"_cap{booster_cap:.0f}"
    )


def fit_thresholds(features: pd.DataFrame, residual_prediction: np.ndarray) -> dict[str, Any]:
    return {
        "residual": {
            quantile: float(np.quantile(residual_prediction, quantile))
            for quantile in RESIDUAL_QUANTILES
        },
        "pressure": {
            feature: {
                quantile: float(features[feature].quantile(quantile))
                for quantile in PRESSURE_QUANTILES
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


def apply_booster(
    prediction: np.ndarray,
    residual_prediction: np.ndarray,
    mask: np.ndarray,
    beta: float,
    booster_cap: float,
) -> np.ndarray:
    correction = beta * np.clip(np.maximum(residual_prediction, 0), 0, booster_cap) * mask.astype(float)
    return np.maximum(prediction + correction, 0)


def build_exp016_predictions(
    y: np.ndarray,
    train: pd.DataFrame,
    test: pd.DataFrame,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    fold_results: list[FoldResult | ResidualFoldResult],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[ResidualFoldResult]]:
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
        split_name="scenario_group_kfold_exp016_rebuild",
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
        split_name="layout_group_holdout_exp016_rebuild",
        test_meta=None,
    )

    exp016_oof = apply_residual_correction(
        base_prediction=exp014_oof,
        residual_prediction=residual_oof,
        alpha=EXP016_ALPHA,
        cap_neg=EXP016_CAP_NEG,
        cap_pos=EXP016_CAP_POS,
    )
    exp016_test = apply_residual_correction(
        base_prediction=exp014_test,
        residual_prediction=residual_test,
        alpha=EXP016_ALPHA,
        cap_neg=EXP016_CAP_NEG,
        cap_pos=EXP016_CAP_POS,
    )
    exp016_layout = apply_residual_correction(
        base_prediction=exp014_layout,
        residual_prediction=layout_residual_oof,
        alpha=EXP016_ALPHA,
        cap_neg=EXP016_CAP_NEG,
        cap_pos=EXP016_CAP_POS,
    )

    return (
        exp016_oof,
        exp016_test,
        exp016_layout,
        residual_oof,
        residual_test,
        layout_residual_oof,
        [*scenario_folds_results, *layout_folds_results],
    )


def summarize_candidate(
    y: np.ndarray,
    prediction: np.ndarray,
    base_prediction: np.ndarray,
    test_prediction: np.ndarray,
    base_test_prediction: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    residual_quantile: float,
    base_cutoff: float,
    pressure_feature: str,
    pressure_quantile: float,
    time_cutoff: int | None,
    beta: float,
    booster_cap: float,
) -> dict[str, Any]:
    metrics = metric_block(y, prediction, base_prediction)
    test_metrics = test_prediction_block(test_prediction, base_test_prediction)
    correction = prediction - base_prediction
    test_correction = test_prediction - base_test_prediction
    return {
        "candidate": candidate_name(
            residual_quantile=residual_quantile,
            base_cutoff=base_cutoff,
            pressure_feature=pressure_feature,
            pressure_quantile=pressure_quantile,
            time_cutoff=time_cutoff,
            beta=beta,
            booster_cap=booster_cap,
        ),
        "residual_quantile": residual_quantile,
        "base_cutoff": base_cutoff,
        "pressure_feature": pressure_feature,
        "pressure_quantile": pressure_quantile,
        "time_cutoff": time_cutoff,
        "beta": beta,
        "booster_cap": booster_cap,
        "train_selected_rate": float(train_mask.mean()),
        "test_selected_rate": float(test_mask.mean()),
        "scenario_mae": metrics["mae"],
        "scenario_delta_vs_exp016": metrics["mae"] - EXP016_SCENARIO_MAE,
        "scenario_tail50_delta_vs_exp016": metrics["tail50_delta"],
        "scenario_low5_delta_vs_exp016": metrics["low5_delta"],
        "scenario_correction_mean_vs_exp016": float(np.mean(correction)),
        "scenario_correction_p95_vs_exp016": float(np.quantile(correction, 0.95)),
        "scenario_correction_p99_vs_exp016": float(np.quantile(correction, 0.99)),
        "layout_mae": None,
        "layout_delta_vs_exp016": None,
        "layout_tail50_delta_vs_exp016": None,
        "layout_low5_delta_vs_exp016": None,
        **test_metrics,
        "test_correction_mean_vs_exp016": float(np.mean(test_correction)),
        "test_correction_p95_vs_exp016": float(np.quantile(test_correction, 0.95)),
        "test_correction_p99_vs_exp016": float(np.quantile(test_correction, 0.99)),
        "write_submission_candidate": False,
    }


def build_candidate_rows(
    y: np.ndarray,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    exp016_oof: np.ndarray,
    exp016_test: np.ndarray,
    residual_oof: np.ndarray,
    residual_test: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    rows: list[dict[str, Any]] = []
    test_predictions: dict[str, np.ndarray] = {}
    thresholds = fit_thresholds(x_train, residual_oof)

    for residual_quantile in RESIDUAL_QUANTILES:
        for base_cutoff in BASE_CUTOFFS:
            for pressure_feature in PRESSURE_FEATURES:
                for pressure_quantile in PRESSURE_QUANTILES:
                    for time_cutoff in TIME_CUTOFFS:
                        train_mask = gate_mask(
                            features=x_train,
                            prediction=exp016_oof,
                            residual_prediction=residual_oof,
                            thresholds=thresholds,
                            residual_quantile=residual_quantile,
                            base_cutoff=base_cutoff,
                            pressure_feature=pressure_feature,
                            pressure_quantile=pressure_quantile,
                            time_cutoff=time_cutoff,
                        )
                        test_mask = gate_mask(
                            features=x_test,
                            prediction=exp016_test,
                            residual_prediction=residual_test,
                            thresholds=thresholds,
                            residual_quantile=residual_quantile,
                            base_cutoff=base_cutoff,
                            pressure_feature=pressure_feature,
                            pressure_quantile=pressure_quantile,
                            time_cutoff=time_cutoff,
                        )
                        if train_mask.mean() == 0.0 or test_mask.mean() == 0.0:
                            continue
                        for beta in BETAS:
                            for booster_cap in BOOSTER_CAPS:
                                prediction = apply_booster(
                                    prediction=exp016_oof,
                                    residual_prediction=residual_oof,
                                    mask=train_mask,
                                    beta=beta,
                                    booster_cap=booster_cap,
                                )
                                test_prediction = apply_booster(
                                    prediction=exp016_test,
                                    residual_prediction=residual_test,
                                    mask=test_mask,
                                    beta=beta,
                                    booster_cap=booster_cap,
                                )
                                row = summarize_candidate(
                                    y=y,
                                    prediction=prediction,
                                    base_prediction=exp016_oof,
                                    test_prediction=test_prediction,
                                    base_test_prediction=exp016_test,
                                    train_mask=train_mask,
                                    test_mask=test_mask,
                                    residual_quantile=residual_quantile,
                                    base_cutoff=base_cutoff,
                                    pressure_feature=pressure_feature,
                                    pressure_quantile=pressure_quantile,
                                    time_cutoff=time_cutoff,
                                    beta=beta,
                                    booster_cap=booster_cap,
                                )
                                rows.append(row)
                                test_predictions[row["candidate"]] = test_prediction

    return rows, test_predictions


def select_for_layout(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in rows
        if row["scenario_delta_vs_exp016"] <= 0.001
        and row["test_p99"] <= 70.0
        and row["test_max"] <= 110.0
        and row["scenario_low5_delta_vs_exp016"] <= 0.03
        and row["test_selected_rate"] <= 0.35
    ]
    candidates.sort(key=lambda row: (row["scenario_mae"], row["test_p99"], row["test_max"]))
    return candidates[:LAYOUT_CANDIDATE_LIMIT]


def attach_layout_metrics(
    rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    y: np.ndarray,
    x_train: pd.DataFrame,
    exp016_layout: np.ndarray,
    layout_residual_oof: np.ndarray,
) -> None:
    row_by_name = {row["candidate"]: row for row in rows}
    layout_thresholds = fit_thresholds(x_train, layout_residual_oof)

    for row in selected_rows:
        mask = gate_mask(
            features=x_train,
            prediction=exp016_layout,
            residual_prediction=layout_residual_oof,
            thresholds=layout_thresholds,
            residual_quantile=float(row["residual_quantile"]),
            base_cutoff=float(row["base_cutoff"]),
            pressure_feature=str(row["pressure_feature"]),
            pressure_quantile=float(row["pressure_quantile"]),
            time_cutoff=None if pd.isna(row["time_cutoff"]) else int(row["time_cutoff"]),
        )
        prediction = apply_booster(
            prediction=exp016_layout,
            residual_prediction=layout_residual_oof,
            mask=mask,
            beta=float(row["beta"]),
            booster_cap=float(row["booster_cap"]),
        )
        metrics = metric_block(y, prediction, exp016_layout)
        target_row = row_by_name[row["candidate"]]
        target_row["layout_mae"] = metrics["mae"]
        target_row["layout_delta_vs_exp016"] = metrics["mae"] - EXP016_LAYOUT_STRESS_MAE
        target_row["layout_tail50_delta_vs_exp016"] = metrics["tail50_delta"]
        target_row["layout_low5_delta_vs_exp016"] = metrics["low5_delta"]


def choose_candidate(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        row
        for row in rows
        if row["layout_delta_vs_exp016"] is not None
        and row["scenario_delta_vs_exp016"] <= -0.001
        and row["layout_delta_vs_exp016"] <= 0.001
        and row["scenario_low5_delta_vs_exp016"] <= 0.02
        and row["test_p99"] <= 70.0
        and row["test_max"] <= 110.0
        and row["test_selected_rate"] <= 0.35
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


def verify_current_best(test: pd.DataFrame, prediction: np.ndarray) -> None:
    if not CURRENT_BEST_SUBMISSION_PATH.exists():
        return
    submission = pd.read_csv(CURRENT_BEST_SUBMISSION_PATH)
    if not submission["ID"].equals(test["ID"]):
        raise ValueError("EXP-016 submission IDs do not match test IDs")
    current = submission[TARGET].to_numpy(dtype=float)
    max_diff = float(np.max(np.abs(current - prediction)))
    if max_diff > 1e-8:
        raise ValueError(f"Rebuilt EXP-016 test predictions drifted: max_diff={max_diff:.12f}")


def write_outputs(
    rows: list[dict[str, Any]],
    fold_results: list[FoldResult | ResidualFoldResult],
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
        "current_best_model": CURRENT_BEST_MODEL,
        "current_best_public": CURRENT_BEST_PUBLIC,
        "exp016_alpha": EXP016_ALPHA,
        "exp016_cap_neg": EXP016_CAP_NEG,
        "exp016_cap_pos": EXP016_CAP_POS,
        "exp014_spec_name": EXP014_SPEC_NAME,
        "exp014_shrinkage": EXP014_SHRINKAGE,
        "exp014_cap": EXP014_CAP,
        "exp014_submission_path": str(EXP014_SUBMISSION_PATH.relative_to(PROJECT_ROOT)),
        "residual_seed": RESIDUAL_SEED,
        "residual_spec": asdict(RESIDUAL_SPEC),
        "residual_quantiles": RESIDUAL_QUANTILES,
        "base_cutoffs": BASE_CUTOFFS,
        "pressure_features": PRESSURE_FEATURES,
        "pressure_quantiles": PRESSURE_QUANTILES,
        "time_cutoffs": TIME_CUTOFFS,
        "betas": BETAS,
        "booster_caps": BOOSTER_CAPS,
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
        [row for row in rows if row["layout_delta_vs_exp016"] is not None],
        key=lambda row: row["scenario_mae"],
    )

    lines = [
        "# EXP-018 Selective Aggressive Residual Booster Summary",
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
        "| candidate | scenario_mae | delta_vs_exp016 | train_selected | test_selected | low5_delta | test_p99 | test_max | layout_delta_vs_exp016 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in top_rows:
        layout_delta = row["layout_delta_vs_exp016"]
        layout_delta_text = f"{layout_delta:.6f}" if layout_delta is not None else ""
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_mae']:.6f} | "
            f"{row['scenario_delta_vs_exp016']:.6f} | "
            f"{row['train_selected_rate']:.6f} | "
            f"{row['test_selected_rate']:.6f} | "
            f"{row['scenario_low5_delta_vs_exp016']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} | "
            f"{layout_delta_text} |"
        )

    lines.extend(
        [
            "",
            "## Layout-Stressed Candidates",
            "",
            "| candidate | scenario_delta_vs_exp016 | layout_delta_vs_exp016 | test_selected | test_p99 | test_max |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in layout_rows:
        lines.append(
            "| "
            f"{row['candidate']} | "
            f"{row['scenario_delta_vs_exp016']:.6f} | "
            f"{row['layout_delta_vs_exp016']:.6f} | "
            f"{row['test_selected_rate']:.6f} | "
            f"{row['test_p99']:.6f} | "
            f"{row['test_max']:.6f} |"
        )

    lines.extend(["", "## Decision Notes", ""])
    if chosen_candidate:
        lines.append("- A selective aggressive booster candidate passed the local/layout gate and was written as an EXP-018 submission candidate.")
    else:
        lines.append("- No selective aggressive booster candidate passed the local/layout gate. Keep EXP-016 as the active submission.")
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
    print("Rebuilding EXP-016 predictions", flush=True)
    (
        exp016_oof,
        exp016_test,
        exp016_layout,
        residual_oof,
        residual_test,
        layout_residual_oof,
        rebuild_folds,
    ) = build_exp016_predictions(
        y=y,
        train=train,
        test=test,
        x_train=x_train,
        x_test=x_test,
        fold_results=fold_results,
    )
    fold_results.extend(rebuild_folds)
    verify_current_best(test, exp016_test)

    print(f"EXP-016 scenario MAE rebuilt: {mae(y, exp016_oof):.6f}", flush=True)
    print(f"EXP-016 layout stress rebuilt: {mae(y, exp016_layout):.6f}", flush=True)

    print("Building selective booster candidates", flush=True)
    rows, test_predictions = build_candidate_rows(
        y=y,
        x_train=x_train,
        x_test=x_test,
        exp016_oof=exp016_oof,
        exp016_test=exp016_test,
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
        exp016_layout=exp016_layout,
        layout_residual_oof=layout_residual_oof,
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
    )

    best_scenario = min(rows, key=lambda row: row["scenario_mae"])
    print("", flush=True)
    print(f"Current best EXP-016 scenario MAE: {EXP016_SCENARIO_MAE:.6f}", flush=True)
    print(
        f"Best scenario candidate: {best_scenario['candidate']} "
        f"mae={best_scenario['scenario_mae']:.6f}, "
        f"delta_vs_exp016={best_scenario['scenario_delta_vs_exp016']:.6f}",
        flush=True,
    )
    if chosen_candidate:
        print(
            f"Submission candidate: {chosen_candidate['candidate']} "
            f"scenario_delta_vs_exp016={chosen_candidate['scenario_delta_vs_exp016']:.6f}, "
            f"layout_delta_vs_exp016={chosen_candidate['layout_delta_vs_exp016']:.6f}",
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
