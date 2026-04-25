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

from src.config import LAYOUT_PATH, N_SPLITS, RANDOM_STATE, TARGET, TRAIN_PATH  # noqa: E402
from src.features import build_operation_with_layout_queue, operation_feature_columns  # noqa: E402
from src.modeling import LGBM_BASELINE_PARAMS, mae, package_versions  # noqa: E402
from src.splits import group_kfold_indices  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
SUMMARY_CSV = REPORT_DIR / "objective_comparison_summary.csv"
SUMMARY_JSON = REPORT_DIR / "objective_comparison_summary.json"
SUMMARY_MD = REPORT_DIR / "objective_comparison_summary.md"


OBJECTIVE_CONFIGS: list[dict[str, Any]] = [
    {
        "objective_name": "regression",
        "params": {"objective": "regression"},
    },
    {
        "objective_name": "regression_l1",
        "params": {"objective": "regression_l1"},
    },
    {
        "objective_name": "huber",
        "params": {"objective": "huber"},
    },
    {
        "objective_name": "quantile_p50",
        "params": {"objective": "quantile", "alpha": 0.5},
    },
]


@dataclass(frozen=True)
class FoldResult:
    experiment: str
    feature_set: str
    objective_name: str
    objective: str
    alpha: float | None
    split: str
    fold: int
    train_rows: int
    valid_rows: int
    scenario_overlap: int
    layout_overlap: int
    feature_count: int
    best_iteration: int
    valid_mae_raw: float
    valid_mae_clip0: float
    prediction_min: float
    prediction_p50: float
    prediction_p99: float
    prediction_max: float
    prediction_mean: float


def quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
        "p01": float(np.quantile(values, 0.01)),
        "p05": float(np.quantile(values, 0.05)),
        "p25": float(np.quantile(values, 0.25)),
        "p50": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
    }


def target_band_stats(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict[str, float | int | str]]:
    bands = [
        ("[0,5)", y_true < 5),
        ("[5,10)", (y_true >= 5) & (y_true < 10)),
        ("[10,20)", (y_true >= 10) & (y_true < 20)),
        ("[20,50)", (y_true >= 20) & (y_true < 50)),
        ("[50,inf)", y_true >= 50),
    ]
    rows: list[dict[str, float | int | str]] = []

    for label, mask in bands:
        if not np.any(mask):
            continue
        residual = y_pred[mask] - y_true[mask]
        rows.append(
            {
                "target_band": label,
                "rows": int(mask.sum()),
                "mae": mae(y_true[mask], y_pred[mask]),
                "bias_pred_minus_true": float(np.mean(residual)),
                "mean_target": float(np.mean(y_true[mask])),
                "mean_prediction": float(np.mean(y_pred[mask])),
            }
        )

    return rows


def make_params(config: dict[str, Any]) -> dict[str, Any]:
    params = dict(LGBM_BASELINE_PARAMS)
    params.update(config["params"])
    return params


def build_splits(train: pd.DataFrame) -> dict[str, list[list[int]]]:
    scenario_ids = train["scenario_id"].astype(str).tolist()
    layout_ids = train["layout_id"].astype(str).tolist()
    return {
        "scenario_group_kfold": group_kfold_indices(scenario_ids, N_SPLITS, RANDOM_STATE),
        "layout_group_holdout": group_kfold_indices(layout_ids, N_SPLITS, RANDOM_STATE),
    }


def evaluate_objective(
    train: pd.DataFrame,
    features: pd.DataFrame,
    config: dict[str, Any],
    split_name: str,
    folds: list[list[int]],
) -> tuple[list[FoldResult], np.ndarray]:
    y = train[TARGET].to_numpy(dtype=float)
    scenario_ids = train["scenario_id"].astype(str).to_numpy()
    layout_ids = train["layout_id"].astype(str).to_numpy()
    all_indices = np.arange(len(train))
    params = make_params(config)
    objective_name = str(config["objective_name"])
    objective = str(params["objective"])
    alpha = params.get("alpha")
    results: list[FoldResult] = []
    oof = np.zeros(len(train), dtype=float)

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
        clipped = np.maximum(prediction, 0)
        train_scenarios = set(scenario_ids[train_indices])
        valid_scenarios = set(scenario_ids[valid_indices])
        train_layouts = set(layout_ids[train_indices])
        valid_layouts = set(layout_ids[valid_indices])
        pred_q = quantiles(prediction)

        result = FoldResult(
            experiment="EXP-004",
            feature_set="FS-03_operation_layout_queue",
            objective_name=objective_name,
            objective=objective,
            alpha=float(alpha) if alpha is not None else None,
            split=split_name,
            fold=fold,
            train_rows=len(train_indices),
            valid_rows=len(valid_indices),
            scenario_overlap=len(train_scenarios & valid_scenarios),
            layout_overlap=len(train_layouts & valid_layouts),
            feature_count=features.shape[1],
            best_iteration=int(model.best_iteration_ or params["n_estimators"]),
            valid_mae_raw=mae(y[valid_indices], prediction),
            valid_mae_clip0=mae(y[valid_indices], clipped),
            prediction_min=pred_q["min"],
            prediction_p50=pred_q["p50"],
            prediction_p99=pred_q["p99"],
            prediction_max=pred_q["max"],
            prediction_mean=pred_q["mean"],
        )
        results.append(result)
        print(
            f"{objective_name} | {split_name} | fold {fold}: "
            f"raw_mae={result.valid_mae_raw:.6f}, "
            f"clip0_mae={result.valid_mae_clip0:.6f}, "
            f"best_iter={result.best_iteration}",
            flush=True,
        )

    return results, oof


def summarize(results: list[FoldResult]) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    keys = sorted({(result.objective_name, result.split) for result in results})

    for objective_name, split in keys:
        matching = [
            result for result in results if result.objective_name == objective_name and result.split == split
        ]
        total_valid_rows = sum(result.valid_rows for result in matching)
        fold_raw = [result.valid_mae_raw for result in matching]
        fold_clip = [result.valid_mae_clip0 for result in matching]
        weighted_raw = (
            sum(result.valid_mae_raw * result.valid_rows for result in matching) / total_valid_rows
        )
        weighted_clip = (
            sum(result.valid_mae_clip0 * result.valid_rows for result in matching) / total_valid_rows
        )
        rows.append(
            {
                "objective_name": objective_name,
                "split": split,
                "folds": len(matching),
                "feature_count": matching[0].feature_count,
                "weighted_mae_raw": weighted_raw,
                "weighted_mae_clip0": weighted_clip,
                "weighted_mae_best_nonnegative": min(weighted_raw, weighted_clip),
                "std_fold_mae_raw": float(np.std(fold_raw, ddof=0)),
                "std_fold_mae_clip0": float(np.std(fold_clip, ddof=0)),
                "mean_best_iteration": float(np.mean([r.best_iteration for r in matching])),
                "mean_prediction_p50": float(np.mean([r.prediction_p50 for r in matching])),
                "mean_prediction_p99": float(np.mean([r.prediction_p99 for r in matching])),
                "mean_prediction_mean": float(np.mean([r.prediction_mean for r in matching])),
            }
        )

    return rows


def scenario_diagnostics(
    train: pd.DataFrame,
    scenario_oof: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    y = train[TARGET].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []

    for objective_name, oof in scenario_oof.items():
        clipped = np.maximum(oof, 0)
        residual = clipped - y
        q = quantiles(clipped)
        residual_q = quantiles(residual)
        high_mask = y >= np.quantile(y, 0.90)
        tail_mask = y >= np.quantile(y, 0.95)
        rows.append(
            {
                "objective_name": objective_name,
                "oof_mae_raw": mae(y, oof),
                "oof_mae_clip0": mae(y, clipped),
                "prediction_quantiles": q,
                "residual_quantiles": residual_q,
                "target_band_stats": target_band_stats(y, clipped),
                "p90_plus_rows": int(high_mask.sum()),
                "p90_plus_mae": mae(y[high_mask], clipped[high_mask]),
                "p90_plus_bias_pred_minus_true": float(np.mean(residual[high_mask])),
                "p95_plus_rows": int(tail_mask.sum()),
                "p95_plus_mae": mae(y[tail_mask], clipped[tail_mask]),
                "p95_plus_bias_pred_minus_true": float(np.mean(residual[tail_mask])),
            }
        )

    return rows


def write_outputs(
    results: list[FoldResult],
    summary_rows: list[dict[str, float | int | str]],
    diagnostics_rows: list[dict[str, Any]],
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    result_rows = [asdict(result) for result in results]

    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "EXP-004",
        "target": TARGET,
        "feature_set": "FS-03_operation_layout_queue",
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "model": "LGBMRegressor",
        "base_model_params": LGBM_BASELINE_PARAMS,
        "objective_configs": OBJECTIVE_CONFIGS,
        "environment": package_versions(),
        "summary": summary_rows,
        "scenario_diagnostics": diagnostics_rows,
        "folds": result_rows,
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")

    scenario_rows = [row for row in summary_rows if row["split"] == "scenario_group_kfold"]
    layout_rows = [row for row in summary_rows if row["split"] == "layout_group_holdout"]
    best_scenario = min(scenario_rows, key=lambda row: float(row["weighted_mae_best_nonnegative"]))

    lines = [
        "# EXP-004 Objective Comparison Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        "- feature_set: `FS-03_operation_layout_queue`",
        "- model: `LGBMRegressor`",
        f"- n_splits: `{N_SPLITS}`",
        f"- random_state: `{RANDOM_STATE}`",
        f"- best_scenario_objective: `{best_scenario['objective_name']}`",
        f"- best_scenario_mae: `{best_scenario['weighted_mae_best_nonnegative']:.6f}`",
        "",
        "## Split Summary",
        "",
        "| objective | split | raw_mae | clip0_mae | best_nonnegative_mae | std_raw | mean_best_iter | pred_p50 | pred_p99 | pred_mean |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in summary_rows:
        lines.append(
            "| "
            f"{row['objective_name']} | "
            f"{row['split']} | "
            f"{row['weighted_mae_raw']:.6f} | "
            f"{row['weighted_mae_clip0']:.6f} | "
            f"{row['weighted_mae_best_nonnegative']:.6f} | "
            f"{row['std_fold_mae_raw']:.6f} | "
            f"{row['mean_best_iteration']:.1f} | "
            f"{row['mean_prediction_p50']:.6f} | "
            f"{row['mean_prediction_p99']:.6f} | "
            f"{row['mean_prediction_mean']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Scenario Ranking",
            "",
            "| rank | objective | scenario_mae | layout_holdout_mae | delta_vs_regression |",
            "| ---: | --- | ---: | ---: | ---: |",
        ]
    )

    scenario_by_objective = {
        str(row["objective_name"]): row for row in scenario_rows
    }
    layout_by_objective = {
        str(row["objective_name"]): row for row in layout_rows
    }
    regression_mae = float(
        scenario_by_objective["regression"]["weighted_mae_best_nonnegative"]
    )
    ranked = sorted(
        scenario_rows,
        key=lambda row: float(row["weighted_mae_best_nonnegative"]),
    )

    for rank, row in enumerate(ranked, start=1):
        objective_name = str(row["objective_name"])
        scenario_mae = float(row["weighted_mae_best_nonnegative"])
        layout_mae = float(layout_by_objective[objective_name]["weighted_mae_best_nonnegative"])
        lines.append(
            "| "
            f"{rank} | "
            f"{objective_name} | "
            f"{scenario_mae:.6f} | "
            f"{layout_mae:.6f} | "
            f"{scenario_mae - regression_mae:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Scenario Tail Diagnostics",
            "",
            "| objective | oof_mae | pred_p50 | pred_p99 | residual_p50 | residual_p99 | p90_plus_mae | p90_plus_bias | p95_plus_mae | p95_plus_bias |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for row in diagnostics_rows:
        pred_q = row["prediction_quantiles"]
        residual_q = row["residual_quantiles"]
        lines.append(
            "| "
            f"{row['objective_name']} | "
            f"{row['oof_mae_clip0']:.6f} | "
            f"{pred_q['p50']:.6f} | "
            f"{pred_q['p99']:.6f} | "
            f"{residual_q['p50']:.6f} | "
            f"{residual_q['p99']:.6f} | "
            f"{row['p90_plus_mae']:.6f} | "
            f"{row['p90_plus_bias_pred_minus_true']:.6f} | "
            f"{row['p95_plus_mae']:.6f} | "
            f"{row['p95_plus_bias_pred_minus_true']:.6f} |"
        )

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("Loading data", flush=True)
    train = pd.read_csv(TRAIN_PATH)
    layout = pd.read_csv(LAYOUT_PATH)

    print("Building FS-03 features", flush=True)
    operation_cols = operation_feature_columns(train)
    features, feature_cols = build_operation_with_layout_queue(
        train,
        layout,
        operation_cols=operation_cols,
    )
    if np.isinf(features.select_dtypes(include=[np.number]).to_numpy()).any():
        raise ValueError("Feature matrix contains inf values")
    print(f"Feature count: {len(feature_cols)}", flush=True)

    splits = build_splits(train)
    all_results: list[FoldResult] = []
    scenario_oof: dict[str, np.ndarray] = {}

    for config in OBJECTIVE_CONFIGS:
        objective_name = str(config["objective_name"])
        print(f"\nObjective: {objective_name}", flush=True)
        for split_name, folds in splits.items():
            print(f"Split: {split_name}", flush=True)
            results, oof = evaluate_objective(train, features, config, split_name, folds)
            all_results.extend(results)
            if split_name == "scenario_group_kfold":
                scenario_oof[objective_name] = oof

    summary_rows = summarize(all_results)
    diagnostics_rows = scenario_diagnostics(train, scenario_oof)
    write_outputs(all_results, summary_rows, diagnostics_rows)

    print("", flush=True)
    print(f"Wrote {SUMMARY_CSV.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}", flush=True)
    print("", flush=True)
    print("Scenario ranking", flush=True)
    ranked = sorted(
        [row for row in summary_rows if row["split"] == "scenario_group_kfold"],
        key=lambda row: float(row["weighted_mae_best_nonnegative"]),
    )
    for row in ranked:
        print(
            f"- {row['objective_name']}: "
            f"{row['weighted_mae_best_nonnegative']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
