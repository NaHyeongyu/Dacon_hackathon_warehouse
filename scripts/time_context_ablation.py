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
SUMMARY_CSV = REPORT_DIR / "time_context_ablation_summary.csv"
SUMMARY_JSON = REPORT_DIR / "time_context_ablation_summary.json"
SUMMARY_MD = REPORT_DIR / "time_context_ablation_summary.md"
IMPORTANCE_CSV = REPORT_DIR / "time_context_ablation_importance.csv"

CURRENT_BEST_EXPERIMENT = "EXP-007 FS-04 regression_l1 seed ensemble"
CURRENT_BEST_SINGLE_SCENARIO_MAE = 8.829092
CURRENT_BEST_SINGLE_LAYOUT_MAE = 8.841973
CURRENT_BEST_ENSEMBLE_SCENARIO_MAE = 8.799663
CURRENT_BEST_PUBLIC = 10.2519772928
CURRENT_BEST_TEST_P99 = 43.384004


@dataclass(frozen=True)
class AblationCandidate:
    key: str
    feature_set: str
    description: str
    context_columns: tuple[str, ...] | None = None
    rolling_windows: tuple[int, ...] = (3,)
    include_lag: bool = True
    include_diff: bool = True
    include_rolling: bool = True
    include_expanding: bool = True


@dataclass(frozen=True)
class FoldResult:
    experiment: str
    candidate_key: str
    feature_set: str
    split: str
    fold: int
    train_rows: int
    valid_rows: int
    feature_count: int
    best_iteration: int
    valid_mae_raw: float
    valid_mae_clip0: float
    prediction_mean: float
    prediction_p50: float
    prediction_p95: float
    prediction_p99: float


CANDIDATES = [
    AblationCandidate(
        key="fs04_full",
        feature_set="FS04_full",
        description="Current FS-04: lag, diff, rolling3 mean/max, expanding mean/max.",
    ),
    AblationCandidate(
        key="fs04_no_expanding",
        feature_set="FS04_no_expanding",
        description="Remove expanding mean/max, keep lag, diff, and rolling3.",
        include_expanding=False,
    ),
    AblationCandidate(
        key="fs04_no_rolling",
        feature_set="FS04_no_rolling",
        description="Remove rolling3 mean/max, keep lag, diff, and expanding.",
        include_rolling=False,
    ),
    AblationCandidate(
        key="fs04_lag_diff_only",
        feature_set="FS04_lag_diff_only",
        description="Keep only lag1 and diff_lag1 time-context features.",
        include_rolling=False,
        include_expanding=False,
    ),
    AblationCandidate(
        key="fs04_rolling2",
        feature_set="FS04_rolling2",
        description="Replace rolling3 mean/max with rolling2 mean/max.",
        rolling_windows=(2,),
    ),
    AblationCandidate(
        key="fs04_core15_full",
        feature_set="FS04_core15_full",
        description="Generate full FS-04 context only for 15 domain-priority variables.",
        context_columns=SCENARIO_CONTEXT_CORE_COLUMNS,
    ),
]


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


def model_params() -> dict[str, Any]:
    params = dict(LGBM_BASELINE_PARAMS)
    params.update({"objective": "regression_l1"})
    return params


def build_splits(train: pd.DataFrame) -> dict[str, list[list[int]]]:
    scenario_ids = train["scenario_id"].astype(str).tolist()
    layout_ids = train["layout_id"].astype(str).tolist()
    return {
        "scenario_group_kfold": group_kfold_indices(scenario_ids, N_SPLITS, RANDOM_STATE),
        "layout_group_holdout": group_kfold_indices(layout_ids, N_SPLITS, RANDOM_STATE),
    }


def build_features(
    data: pd.DataFrame,
    layout: pd.DataFrame,
    operation_cols: list[str],
    candidate: AblationCandidate,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    return build_operation_with_layout_queue_time_context(
        data=data,
        layout=layout,
        operation_cols=operation_cols,
        feature_columns=feature_columns,
        context_columns=candidate.context_columns,
        rolling_windows=candidate.rolling_windows,
        include_lag=candidate.include_lag,
        include_diff=candidate.include_diff,
        include_rolling=candidate.include_rolling,
        include_expanding=candidate.include_expanding,
    )


def assert_feature_matrix(name: str, features: pd.DataFrame) -> None:
    numeric = features.select_dtypes(include=[np.number])
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError(f"{name} contains inf values")


def evaluate_candidate_split(
    train: pd.DataFrame,
    features: pd.DataFrame,
    test_features: pd.DataFrame | None,
    candidate: AblationCandidate,
    split_name: str,
    folds: list[list[int]],
) -> tuple[list[FoldResult], np.ndarray, np.ndarray | None, list[dict[str, Any]]]:
    y = train[TARGET].to_numpy(dtype=float)
    all_indices = np.arange(len(train))
    params = model_params()
    oof_raw = np.zeros(len(train), dtype=float)
    test_raw = np.zeros(len(test_features), dtype=float) if test_features is not None else None
    fold_results: list[FoldResult] = []
    gain_importance = np.zeros(features.shape[1], dtype=float)
    split_importance = np.zeros(features.shape[1], dtype=float)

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
        oof_raw[valid_indices] = prediction
        if test_features is not None and test_raw is not None:
            test_raw += model.predict(test_features, num_iteration=model.best_iteration_) / N_SPLITS

        gain_importance += model.booster_.feature_importance(importance_type="gain")
        split_importance += model.booster_.feature_importance(importance_type="split")
        prediction_clip0 = np.maximum(prediction, 0)
        prediction_q = quantiles(prediction_clip0)
        fold_result = FoldResult(
            experiment="EXP-008",
            candidate_key=candidate.key,
            feature_set=candidate.feature_set,
            split=split_name,
            fold=fold,
            train_rows=len(train_indices),
            valid_rows=len(valid_indices),
            feature_count=features.shape[1],
            best_iteration=int(model.best_iteration_ or params["n_estimators"]),
            valid_mae_raw=mae(y[valid_indices], prediction),
            valid_mae_clip0=mae(y[valid_indices], prediction_clip0),
            prediction_mean=prediction_q["mean"],
            prediction_p50=prediction_q["p50"],
            prediction_p95=prediction_q["p95"],
            prediction_p99=prediction_q["p99"],
        )
        fold_results.append(fold_result)
        print(
            f"{candidate.feature_set} | {split_name} | fold {fold}: "
            f"clip0_mae={fold_result.valid_mae_clip0:.6f}, "
            f"best_iter={fold_result.best_iteration}",
            flush=True,
        )

    importance_rows = []
    for feature, gain, split in zip(features.columns, gain_importance, split_importance, strict=True):
        importance_rows.append(
            {
                "candidate_key": candidate.key,
                "feature_set": candidate.feature_set,
                "split": split_name,
                "feature": feature,
                "gain_importance": float(gain / len(folds)),
                "split_importance": float(split / len(folds)),
            }
        )

    return fold_results, oof_raw, test_raw, importance_rows


def target_tail_stats(y: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    residual = prediction - y
    p90_mask = y >= np.quantile(y, 0.90)
    p95_mask = y >= np.quantile(y, 0.95)
    return {
        "p90_plus_rows": int(p90_mask.sum()),
        "p90_plus_mae": mae(y[p90_mask], prediction[p90_mask]),
        "p90_plus_bias": float(np.mean(residual[p90_mask])),
        "p95_plus_rows": int(p95_mask.sum()),
        "p95_plus_mae": mae(y[p95_mask], prediction[p95_mask]),
        "p95_plus_bias": float(np.mean(residual[p95_mask])),
    }


def summarize(
    candidates: list[AblationCandidate],
    fold_results: list[FoldResult],
    oofs: dict[tuple[str, str], np.ndarray],
    test_predictions: dict[str, np.ndarray],
    y: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for candidate in candidates:
        for split in ["scenario_group_kfold", "layout_group_holdout"]:
            matching = [
                result
                for result in fold_results
                if result.candidate_key == candidate.key and result.split == split
            ]
            total_valid_rows = sum(result.valid_rows for result in matching)
            weighted_raw = (
                sum(result.valid_mae_raw * result.valid_rows for result in matching)
                / total_valid_rows
            )
            weighted_clip0 = (
                sum(result.valid_mae_clip0 * result.valid_rows for result in matching)
                / total_valid_rows
            )
            oof_clip0 = np.maximum(oofs[(candidate.key, split)], 0)
            oof_q = quantiles(oof_clip0)
            row = {
                "candidate_key": candidate.key,
                "feature_set": candidate.feature_set,
                "description": candidate.description,
                "split": split,
                "folds": len(matching),
                "feature_count": matching[0].feature_count,
                "weighted_mae_raw": weighted_raw,
                "weighted_mae_clip0": weighted_clip0,
                "std_fold_mae_clip0": float(
                    np.std([result.valid_mae_clip0 for result in matching], ddof=0)
                ),
                "mean_best_iteration": float(np.mean([r.best_iteration for r in matching])),
                "prediction_mean": oof_q["mean"],
                "prediction_p50": oof_q["p50"],
                "prediction_p95": oof_q["p95"],
                "prediction_p99": oof_q["p99"],
                **target_tail_stats(y, oof_clip0),
            }
            if split == "scenario_group_kfold":
                test_q = quantiles(np.maximum(test_predictions[candidate.key], 0))
                row.update(
                    {
                        "delta_vs_current_single_scenario": weighted_clip0
                        - CURRENT_BEST_SINGLE_SCENARIO_MAE,
                        "delta_vs_current_ensemble_scenario": weighted_clip0
                        - CURRENT_BEST_ENSEMBLE_SCENARIO_MAE,
                        "test_mean": test_q["mean"],
                        "test_p50": test_q["p50"],
                        "test_p95": test_q["p95"],
                        "test_p99": test_q["p99"],
                        "test_max": test_q["max"],
                        "test_p99_delta_vs_current": test_q["p99"] - CURRENT_BEST_TEST_P99,
                    }
                )
            else:
                row.update(
                    {
                        "delta_vs_current_single_scenario": None,
                        "delta_vs_current_ensemble_scenario": None,
                        "test_mean": None,
                        "test_p50": None,
                        "test_p95": None,
                        "test_p99": None,
                        "test_max": None,
                        "test_p99_delta_vs_current": None,
                    }
                )
            rows.append(row)

    baseline_by_split = {
        row["split"]: row for row in rows if row["candidate_key"] == "fs04_full"
    }
    for row in rows:
        baseline = baseline_by_split[row["split"]]
        row["delta_vs_fs04_full"] = row["weighted_mae_clip0"] - baseline["weighted_mae_clip0"]

    return rows


def write_outputs(
    candidates: list[AblationCandidate],
    fold_results: list[FoldResult],
    summary_rows: list[dict[str, Any]],
    importance_rows: list[dict[str, Any]],
    y: np.ndarray,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    top_importance_rows: list[dict[str, Any]] = []
    for (candidate_key, split), group in pd.DataFrame(importance_rows).groupby(
        ["candidate_key", "split"],
        sort=False,
    ):
        ranked = group.sort_values("gain_importance", ascending=False).head(40)
        top_importance_rows.extend(ranked.to_dict(orient="records"))

    with IMPORTANCE_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(top_importance_rows[0]))
        writer.writeheader()
        writer.writerows(top_importance_rows)

    scenario_rows = [row for row in summary_rows if row["split"] == "scenario_group_kfold"]
    layout_rows = [row for row in summary_rows if row["split"] == "layout_group_holdout"]
    best_scenario = min(scenario_rows, key=lambda row: row["weighted_mae_clip0"])
    baseline_scenario = next(row for row in scenario_rows if row["candidate_key"] == "fs04_full")

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "EXP-008",
        "purpose": "Validate FS-04 time-context pruning and rolling-window hypotheses.",
        "target": TARGET,
        "objective_name": "regression_l1",
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "current_best_experiment": CURRENT_BEST_EXPERIMENT,
        "current_best_single_scenario_mae": CURRENT_BEST_SINGLE_SCENARIO_MAE,
        "current_best_single_layout_mae": CURRENT_BEST_SINGLE_LAYOUT_MAE,
        "current_best_ensemble_scenario_mae": CURRENT_BEST_ENSEMBLE_SCENARIO_MAE,
        "current_best_public": CURRENT_BEST_PUBLIC,
        "current_best_test_p99": CURRENT_BEST_TEST_P99,
        "environment": package_versions(),
        "candidates": [asdict(candidate) for candidate in candidates],
        "summary": summary_rows,
        "folds": [asdict(result) for result in fold_results],
        "top_importance": top_importance_rows,
        "target_quantiles": quantiles(y),
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")

    lines = [
        "# EXP-008 Time Context Ablation Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        "- objective_name: `regression_l1`",
        f"- current_best: `{CURRENT_BEST_EXPERIMENT}`",
        f"- current_best_single_scenario_mae: `{CURRENT_BEST_SINGLE_SCENARIO_MAE:.6f}`",
        f"- current_best_ensemble_scenario_mae: `{CURRENT_BEST_ENSEMBLE_SCENARIO_MAE:.6f}`",
        f"- current_best_public: `{CURRENT_BEST_PUBLIC:.10f}`",
        f"- baseline_single_scenario_mae: `{baseline_scenario['weighted_mae_clip0']:.6f}`",
        f"- best_single_scenario_candidate: `{best_scenario['feature_set']}`",
        f"- best_single_scenario_mae: `{best_scenario['weighted_mae_clip0']:.6f}`",
        f"- best_delta_vs_fs04_full: `{best_scenario['delta_vs_fs04_full']:.6f}`",
        "",
        "## Summary",
        "",
        "| candidate | split | features | mae_clip0 | delta_vs_full | delta_vs_ensemble | test_p50 | test_p95 | test_p99 | test_p99_delta | p95_tail_bias |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in summary_rows:
        delta_ensemble = row["delta_vs_current_ensemble_scenario"]
        delta_ensemble_text = f"{delta_ensemble:.6f}" if delta_ensemble is not None else ""
        test_p50 = f"{row['test_p50']:.6f}" if row["test_p50"] is not None else ""
        test_p95 = f"{row['test_p95']:.6f}" if row["test_p95"] is not None else ""
        test_p99 = f"{row['test_p99']:.6f}" if row["test_p99"] is not None else ""
        test_p99_delta = (
            f"{row['test_p99_delta_vs_current']:.6f}"
            if row["test_p99_delta_vs_current"] is not None
            else ""
        )
        lines.append(
            "| "
            f"{row['feature_set']} | "
            f"{row['split']} | "
            f"{row['feature_count']} | "
            f"{row['weighted_mae_clip0']:.6f} | "
            f"{row['delta_vs_fs04_full']:.6f} | "
            f"{delta_ensemble_text} | "
            f"{test_p50} | "
            f"{test_p95} | "
            f"{test_p99} | "
            f"{test_p99_delta} | "
            f"{row['p95_plus_bias']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Decision Notes",
            "",
        ]
    )
    if best_scenario["candidate_key"] == "fs04_full":
        lines.append("- None of the ablation variants beat the current full FS-04 single-seed baseline.")
    else:
        lines.append(
            f"- `{best_scenario['feature_set']}` beat full FS-04 locally; next step is a seed ensemble candidate if layout holdout is also stable."
        )
    lines.append("- Root `submission.csv` is not changed by this validation-only experiment.")

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("Loading data", flush=True)
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    layout = pd.read_csv(LAYOUT_PATH)
    operation_cols = operation_feature_columns(train)
    splits = build_splits(train)
    y = train[TARGET].to_numpy(dtype=float)

    all_fold_results: list[FoldResult] = []
    all_importance_rows: list[dict[str, Any]] = []
    oofs: dict[tuple[str, str], np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for candidate in CANDIDATES:
        print(f"\nBuilding {candidate.feature_set}", flush=True)
        x_train, feature_cols = build_features(
            data=train,
            layout=layout,
            operation_cols=operation_cols,
            candidate=candidate,
        )
        x_test, test_feature_cols = build_features(
            data=test,
            layout=layout,
            operation_cols=operation_cols,
            candidate=candidate,
            feature_columns=feature_cols,
        )
        if feature_cols != test_feature_cols:
            raise ValueError(f"{candidate.feature_set} train/test columns are not aligned")
        assert_feature_matrix(candidate.feature_set, x_train)
        assert_feature_matrix(candidate.feature_set, x_test)
        print(f"Feature count: {len(feature_cols)}", flush=True)

        for split_name, folds in splits.items():
            print(f"\nEvaluating {candidate.feature_set} | {split_name}", flush=True)
            split_test_features = x_test if split_name == "scenario_group_kfold" else None
            fold_results, oof_raw, test_raw, importance_rows = evaluate_candidate_split(
                train=train,
                features=x_train,
                test_features=split_test_features,
                candidate=candidate,
                split_name=split_name,
                folds=folds,
            )
            all_fold_results.extend(fold_results)
            all_importance_rows.extend(importance_rows)
            oofs[(candidate.key, split_name)] = oof_raw
            if test_raw is not None:
                test_predictions[candidate.key] = test_raw

    summary_rows = summarize(CANDIDATES, all_fold_results, oofs, test_predictions, y)
    write_outputs(CANDIDATES, all_fold_results, summary_rows, all_importance_rows, y)

    print("", flush=True)
    for row in summary_rows:
        print(
            f"{row['feature_set']} | {row['split']}: "
            f"mae={row['weighted_mae_clip0']:.6f}, "
            f"delta_vs_full={row['delta_vs_fs04_full']:.6f}",
            flush=True,
        )
    print(f"Wrote {SUMMARY_CSV.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {IMPORTANCE_CSV.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
