from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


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
    build_operation_with_layout,
    build_operation_with_layout_queue,
    build_operation_with_layout_queue_time_context,
    operation_feature_columns,
)
from src.modeling import LGBM_BASELINE_PARAMS, mae, package_versions  # noqa: E402
from src.paths import SUBMISSION_DIR  # noqa: E402
from src.splits import group_kfold_indices  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
FEATURE_SET_KEY = os.environ.get("FEATURE_SET", "fs02").lower()
if FEATURE_SET_KEY not in {"fs02", "fs03", "fs04"}:
    raise ValueError("FEATURE_SET must be one of 'fs02', 'fs03', or 'fs04'")

OBJECTIVE_KEY = os.environ.get("OBJECTIVE_KEY", "regression").lower()
OBJECTIVE_CONFIGS = {
    "regression": {"objective_name": "regression", "params": {"objective": "regression"}},
    "regression_l1": {
        "objective_name": "regression_l1",
        "params": {"objective": "regression_l1"},
    },
    "huber": {"objective_name": "huber", "params": {"objective": "huber"}},
    "quantile_p50": {
        "objective_name": "quantile_p50",
        "params": {"objective": "quantile", "alpha": 0.5},
    },
}
if OBJECTIVE_KEY not in OBJECTIVE_CONFIGS:
    raise ValueError(f"OBJECTIVE_KEY must be one of {sorted(OBJECTIVE_CONFIGS)}")

OBJECTIVE_NAME = OBJECTIVE_CONFIGS[OBJECTIVE_KEY]["objective_name"]
MODEL_PARAMS = dict(LGBM_BASELINE_PARAMS)
MODEL_PARAMS.update(OBJECTIVE_CONFIGS[OBJECTIVE_KEY]["params"])

EXPERIMENT_NAME = (
    "EXP-001"
    if FEATURE_SET_KEY == "fs02" and OBJECTIVE_KEY == "regression"
    else "EXP-003"
    if FEATURE_SET_KEY == "fs03" and OBJECTIVE_KEY == "regression"
    else "EXP-007"
    if FEATURE_SET_KEY == "fs04"
    else "EXP-004"
)
FEATURE_SET_NAME = (
    "FS-02_operation_layout"
    if FEATURE_SET_KEY == "fs02"
    else "FS-04_operation_layout_queue_time_context"
    if FEATURE_SET_KEY == "fs04"
    else "FS-03_operation_layout_queue"
)
if FEATURE_SET_KEY == "fs02" and OBJECTIVE_KEY == "regression":
    OUTPUT_NAME = "submission_exp001_fs02_lgbm.csv"
elif FEATURE_SET_KEY == "fs03" and OBJECTIVE_KEY == "regression":
    OUTPUT_NAME = "submission_exp003_fs03_lgbm.csv"
elif FEATURE_SET_KEY == "fs04":
    OUTPUT_NAME = f"submission_exp007_fs04_{OBJECTIVE_KEY}_lgbm.csv"
else:
    OUTPUT_NAME = f"submission_exp004_{FEATURE_SET_KEY}_{OBJECTIVE_KEY}_lgbm.csv"
SUBMISSION_PATH = SUBMISSION_DIR / OUTPUT_NAME
ROOT_SUBMISSION_PATH = PROJECT_ROOT / "submission.csv"
SUMMARY_SUFFIX = (
    FEATURE_SET_KEY if OBJECTIVE_KEY == "regression" else f"{FEATURE_SET_KEY}_{OBJECTIVE_KEY}"
)
SUMMARY_JSON = REPORT_DIR / f"submission_{SUMMARY_SUFFIX}_summary.json"
SUMMARY_MD = REPORT_DIR / f"submission_{SUMMARY_SUFFIX}_summary.md"


@dataclass(frozen=True)
class FoldResult:
    fold: int
    train_rows: int
    valid_rows: int
    train_scenarios: int
    valid_scenarios: int
    scenario_overlap: int
    train_layouts: int
    valid_layouts: int
    layout_overlap: int
    best_iteration: int
    valid_mae_raw: float
    valid_mae_clip0: float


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


def make_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    layout: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    operation_cols = operation_feature_columns(train)
    builders = {
        "fs02": build_operation_with_layout,
        "fs03": build_operation_with_layout_queue,
        "fs04": build_operation_with_layout_queue_time_context,
    }
    builder = builders[FEATURE_SET_KEY]
    x_train, feature_cols = builder(train, layout, operation_cols=operation_cols)
    x_test, test_feature_cols = builder(
        test,
        layout,
        operation_cols=operation_cols,
        feature_columns=feature_cols,
    )

    if feature_cols != test_feature_cols:
        raise ValueError("Train/test feature columns are not aligned")
    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("Train/test feature counts are not aligned")

    return x_train, x_test, operation_cols, feature_cols


def write_submission(test: pd.DataFrame, sample_submission: pd.DataFrame, prediction: np.ndarray) -> None:
    if len(test) != len(prediction):
        raise ValueError("Prediction length does not match test row count")
    if not sample_submission["ID"].equals(test["ID"]):
        raise ValueError("sample_submission IDs do not match test IDs")

    submission = sample_submission.copy()
    submission[TARGET] = prediction

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    submission.to_csv(SUBMISSION_PATH, index=False, encoding="utf-8")
    submission.to_csv(ROOT_SUBMISSION_PATH, index=False, encoding="utf-8")


def write_reports(
    fold_results: list[FoldResult],
    y: np.ndarray,
    oof_raw: np.ndarray,
    oof_clip0: np.ndarray,
    test_raw: np.ndarray,
    test_clip0: np.ndarray,
    feature_cols: list[str],
    use_clip0: bool,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": EXPERIMENT_NAME,
        "submission_path": str(SUBMISSION_PATH.relative_to(PROJECT_ROOT)),
        "root_submission_path": str(ROOT_SUBMISSION_PATH.relative_to(PROJECT_ROOT)),
        "train_path": str(TRAIN_PATH.relative_to(PROJECT_ROOT)),
        "test_path": str(TEST_PATH.relative_to(PROJECT_ROOT)),
        "layout_path": str(LAYOUT_PATH.relative_to(PROJECT_ROOT)),
        "sample_submission_path": str(SAMPLE_SUBMISSION_PATH.relative_to(PROJECT_ROOT)),
        "target": TARGET,
        "feature_set": FEATURE_SET_NAME,
        "feature_count": len(feature_cols),
        "split": "scenario_group_kfold",
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "model": "LGBMRegressor",
        "objective_name": OBJECTIVE_NAME,
        "model_params": MODEL_PARAMS,
        "environment": package_versions(),
        "oof_mae_raw": mae(y, oof_raw),
        "oof_mae_clip0": mae(y, oof_clip0),
        "use_clip0_for_submission": use_clip0,
        "folds": [asdict(result) for result in fold_results],
        "target_quantiles": quantiles(y),
        "oof_raw_quantiles": quantiles(oof_raw),
        "oof_clip0_quantiles": quantiles(oof_clip0),
        "test_raw_quantiles": quantiles(test_raw),
        "test_clip0_quantiles": quantiles(test_clip0),
    }

    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")

    lines = [
        f"# Submission {EXPERIMENT_NAME} Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        f"- feature_set: `{FEATURE_SET_NAME}`",
        "- split: `scenario_group_kfold`",
        "- model: `LGBMRegressor`",
        f"- objective_name: `{OBJECTIVE_NAME}`",
        f"- feature_count: `{len(feature_cols)}`",
        f"- submission_path: `{payload['submission_path']}`",
        f"- root_submission_path: `{payload['root_submission_path']}`",
        f"- oof_mae_raw: `{payload['oof_mae_raw']:.6f}`",
        f"- oof_mae_clip0: `{payload['oof_mae_clip0']:.6f}`",
        f"- use_clip0_for_submission: `{use_clip0}`",
        "",
        "## Fold Results",
        "",
        "| fold | valid_mae_raw | valid_mae_clip0 | best_iter | scenario_overlap | layout_overlap |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for result in fold_results:
        lines.append(
            "| "
            f"{result.fold} | "
            f"{result.valid_mae_raw:.6f} | "
            f"{result.valid_mae_clip0:.6f} | "
            f"{result.best_iteration} | "
            f"{result.scenario_overlap} | "
            f"{result.layout_overlap} |"
        )

    lines.extend(
        [
            "",
            "## Prediction Quantiles",
            "",
            "| source | min | p01 | p50 | p99 | max | mean |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for name, values in [
        ("target", payload["target_quantiles"]),
        ("oof_raw", payload["oof_raw_quantiles"]),
        ("oof_clip0", payload["oof_clip0_quantiles"]),
        ("test_raw", payload["test_raw_quantiles"]),
        ("test_clip0", payload["test_clip0_quantiles"]),
    ]:
        lines.append(
            "| "
            f"{name} | "
            f"{values['min']:.6f} | "
            f"{values['p01']:.6f} | "
            f"{values['p50']:.6f} | "
            f"{values['p99']:.6f} | "
            f"{values['max']:.6f} | "
            f"{values['mean']:.6f} |"
        )

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("Loading data", flush=True)
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    layout = pd.read_csv(LAYOUT_PATH)
    sample_submission = pd.read_csv(SAMPLE_SUBMISSION_PATH)

    print(f"Building {FEATURE_SET_NAME} features", flush=True)
    print(f"Using objective: {OBJECTIVE_NAME}", flush=True)
    x_train, x_test, _, feature_cols = make_features(train, test, layout)
    y = train[TARGET].to_numpy(dtype=float)

    folds = group_kfold_indices(train["scenario_id"].astype(str).tolist(), N_SPLITS, RANDOM_STATE)
    all_indices = np.arange(len(train))
    oof_raw = np.zeros(len(train), dtype=float)
    test_raw = np.zeros(len(test), dtype=float)
    fold_results: list[FoldResult] = []

    for fold, valid_indices_list in enumerate(folds, start=1):
        valid_indices = np.array(valid_indices_list, dtype=int)
        train_indices = np.setdiff1d(all_indices, valid_indices, assume_unique=False)

        model = LGBMRegressor(**MODEL_PARAMS)
        model.fit(
            x_train.iloc[train_indices],
            y[train_indices],
            eval_set=[(x_train.iloc[valid_indices], y[valid_indices])],
            eval_metric="mae",
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )

        valid_pred = model.predict(x_train.iloc[valid_indices], num_iteration=model.best_iteration_)
        test_pred = model.predict(x_test, num_iteration=model.best_iteration_)
        oof_raw[valid_indices] = valid_pred
        test_raw += test_pred / N_SPLITS

        train_scenarios = set(train.iloc[train_indices]["scenario_id"].astype(str))
        valid_scenarios = set(train.iloc[valid_indices]["scenario_id"].astype(str))
        train_layouts = set(train.iloc[train_indices]["layout_id"].astype(str))
        valid_layouts = set(train.iloc[valid_indices]["layout_id"].astype(str))

        result = FoldResult(
            fold=fold,
            train_rows=len(train_indices),
            valid_rows=len(valid_indices),
            train_scenarios=len(train_scenarios),
            valid_scenarios=len(valid_scenarios),
            scenario_overlap=len(train_scenarios & valid_scenarios),
            train_layouts=len(train_layouts),
            valid_layouts=len(valid_layouts),
            layout_overlap=len(train_layouts & valid_layouts),
            best_iteration=int(model.best_iteration_ or MODEL_PARAMS["n_estimators"]),
            valid_mae_raw=mae(y[valid_indices], valid_pred),
            valid_mae_clip0=mae(y[valid_indices], np.maximum(valid_pred, 0)),
        )
        fold_results.append(result)
        print(
            f"fold {fold}: raw_mae={result.valid_mae_raw:.6f}, "
            f"clip0_mae={result.valid_mae_clip0:.6f}, best_iter={result.best_iteration}",
            flush=True,
        )

    oof_clip0 = np.maximum(oof_raw, 0)
    test_clip0 = np.maximum(test_raw, 0)
    use_clip0 = mae(y, oof_clip0) <= mae(y, oof_raw)
    submission_prediction = test_clip0 if use_clip0 else test_raw

    write_submission(test, sample_submission, submission_prediction)
    write_reports(fold_results, y, oof_raw, oof_clip0, test_raw, test_clip0, feature_cols, use_clip0)

    print("", flush=True)
    print(f"OOF raw MAE: {mae(y, oof_raw):.6f}", flush=True)
    print(f"OOF clip0 MAE: {mae(y, oof_clip0):.6f}", flush=True)
    print(f"Use clip0 for submission: {use_clip0}", flush=True)
    print(f"Wrote {SUBMISSION_PATH.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {ROOT_SUBMISSION_PATH.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
