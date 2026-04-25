from __future__ import annotations

import csv
import json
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

from src.config import LAYOUT_PATH, N_SPLITS, RANDOM_STATE, TARGET, TRAIN_PATH  # noqa: E402
from src.features import build_operation_only, build_operation_with_layout  # noqa: E402
from src.modeling import LGBM_BASELINE_PARAMS, mae, package_versions  # noqa: E402
from src.splits import group_kfold_indices, random_kfold_indices  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
SUMMARY_CSV = REPORT_DIR / "feature_baseline_summary.csv"
SUMMARY_JSON = REPORT_DIR / "feature_baseline_summary.json"
SUMMARY_MD = REPORT_DIR / "feature_baseline_summary.md"
ENV_TXT = REPORT_DIR / "environment_versions.txt"


MODEL_PARAMS = LGBM_BASELINE_PARAMS


@dataclass(frozen=True)
class FoldResult:
    experiment: str
    feature_set: str
    split: str
    fold: int
    train_rows: int
    valid_rows: int
    train_scenarios: int
    valid_scenarios: int
    scenario_overlap: int
    train_layouts: int
    valid_layouts: int
    layout_overlap: int
    feature_count: int
    best_iteration: int
    valid_mae: float


def write_environment_report() -> None:
    versions = package_versions()
    lines = ["# Environment Versions", ""]
    for name, version in versions.items():
        lines.append(f"{name}: {version}")

    try:
        import subprocess

        completed = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            check=True,
            capture_output=True,
            text=True,
        )
        lines.extend(["", "# pip freeze", "", completed.stdout.strip()])
    except Exception as exc:  # pragma: no cover - best-effort reporting
        lines.extend(["", "# pip freeze", "", f"Failed to collect pip freeze: {exc}"])

    ENV_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_splits(train: pd.DataFrame) -> dict[str, list[list[int]]]:
    n_rows = len(train)
    scenario_ids = train["scenario_id"].astype(str).tolist()
    layout_ids = train["layout_id"].astype(str).tolist()
    return {
        "random_kfold": random_kfold_indices(n_rows, N_SPLITS, RANDOM_STATE),
        "scenario_group_kfold": group_kfold_indices(scenario_ids, N_SPLITS, RANDOM_STATE),
        "layout_group_holdout": group_kfold_indices(layout_ids, N_SPLITS, RANDOM_STATE),
    }


def evaluate_feature_set(
    train: pd.DataFrame,
    features: pd.DataFrame,
    feature_set: str,
    split_name: str,
    folds: list[list[int]],
) -> list[FoldResult]:
    y = train[TARGET].to_numpy(dtype=float)
    scenario_ids = train["scenario_id"].astype(str).to_numpy()
    layout_ids = train["layout_id"].astype(str).to_numpy()
    all_indices = np.arange(len(train))

    results: list[FoldResult] = []

    for fold, valid_indices_list in enumerate(folds, start=1):
        valid_indices = np.array(valid_indices_list, dtype=int)
        train_indices = np.setdiff1d(all_indices, valid_indices, assume_unique=False)

        x_train = features.iloc[train_indices]
        y_train = y[train_indices]
        x_valid = features.iloc[valid_indices]
        y_valid = y[valid_indices]

        model = LGBMRegressor(**MODEL_PARAMS)
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_valid, y_valid)],
            eval_metric="mae",
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )

        prediction = model.predict(x_valid, num_iteration=model.best_iteration_)

        train_scenarios = set(scenario_ids[train_indices])
        valid_scenarios = set(scenario_ids[valid_indices])
        train_layouts = set(layout_ids[train_indices])
        valid_layouts = set(layout_ids[valid_indices])

        results.append(
            FoldResult(
                experiment="EXP-001",
                feature_set=feature_set,
                split=split_name,
                fold=fold,
                train_rows=len(train_indices),
                valid_rows=len(valid_indices),
                train_scenarios=len(train_scenarios),
                valid_scenarios=len(valid_scenarios),
                scenario_overlap=len(train_scenarios & valid_scenarios),
                train_layouts=len(train_layouts),
                valid_layouts=len(valid_layouts),
                layout_overlap=len(train_layouts & valid_layouts),
                feature_count=features.shape[1],
                best_iteration=int(model.best_iteration_ or MODEL_PARAMS["n_estimators"]),
                valid_mae=mae(y_valid, prediction),
            )
        )

        latest = results[-1]
        print(
            f"{feature_set} | {split_name} | fold {fold}: "
            f"mae={latest.valid_mae:.6f}, best_iter={latest.best_iteration}",
            flush=True,
        )

    return results


def summarize(results: list[FoldResult]) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    keys = sorted({(result.feature_set, result.split) for result in results})

    for feature_set, split in keys:
        matching = [
            result for result in results if result.feature_set == feature_set and result.split == split
        ]
        total_valid_rows = sum(result.valid_rows for result in matching)
        weighted_mae = (
            sum(result.valid_mae * result.valid_rows for result in matching) / total_valid_rows
        )
        fold_maes = [result.valid_mae for result in matching]
        rows.append(
            {
                "feature_set": feature_set,
                "split": split,
                "folds": len(matching),
                "feature_count": matching[0].feature_count,
                "weighted_mae": weighted_mae,
                "mean_fold_mae": float(np.mean(fold_maes)),
                "std_fold_mae": float(np.std(fold_maes, ddof=0)),
                "min_fold_mae": min(fold_maes),
                "max_fold_mae": max(fold_maes),
                "mean_best_iteration": float(np.mean([r.best_iteration for r in matching])),
                "mean_scenario_overlap": float(np.mean([r.scenario_overlap for r in matching])),
                "mean_layout_overlap": float(np.mean([r.layout_overlap for r in matching])),
            }
        )

    return rows


def write_csv(results: list[FoldResult]) -> None:
    rows = [asdict(result) for result in results]
    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(results: list[FoldResult]) -> None:
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "EXP-001",
        "train_path": str(TRAIN_PATH.relative_to(PROJECT_ROOT)),
        "layout_path": str(LAYOUT_PATH.relative_to(PROJECT_ROOT)),
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "model": "LGBMRegressor",
        "model_params": MODEL_PARAMS,
        "environment": package_versions(),
        "summary": summarize(results),
        "folds": [asdict(result) for result in results],
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")


def write_markdown(results: list[FoldResult]) -> None:
    summary_rows = summarize(results)
    lines = [
        "# Feature Baseline Summary",
        "",
        f"- created_at_utc: `{datetime.now(timezone.utc).isoformat()}`",
        "- experiment: `EXP-001`",
        "- model: `LGBMRegressor`",
        "- objective: `regression`",
        f"- target: `{TARGET}`",
        f"- n_splits: `{N_SPLITS}`",
        f"- random_state: `{RANDOM_STATE}`",
        "",
        "## Environment",
        "",
    ]

    for name, version in package_versions().items():
        lines.append(f"- {name}: `{version}`")

    lines.extend(
        [
            "",
            "## Split Summary",
            "",
            "| feature_set | split | features | weighted_mae | std_fold_mae | min_fold_mae | max_fold_mae | mean_best_iter | scenario_overlap | layout_overlap |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for row in summary_rows:
        lines.append(
            "| "
            f"{row['feature_set']} | "
            f"{row['split']} | "
            f"{row['feature_count']} | "
            f"{row['weighted_mae']:.6f} | "
            f"{row['std_fold_mae']:.6f} | "
            f"{row['min_fold_mae']:.6f} | "
            f"{row['max_fold_mae']:.6f} | "
            f"{row['mean_best_iteration']:.1f} | "
            f"{row['mean_scenario_overlap']:.2f} | "
            f"{row['mean_layout_overlap']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Fold Details",
            "",
            "| feature_set | split | fold | valid_mae | best_iter | valid_rows | scenario_overlap | layout_overlap |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for result in results:
        lines.append(
            "| "
            f"{result.feature_set} | "
            f"{result.split} | "
            f"{result.fold} | "
            f"{result.valid_mae:.6f} | "
            f"{result.best_iteration} | "
            f"{result.valid_rows} | "
            f"{result.scenario_overlap} | "
            f"{result.layout_overlap} |"
        )

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    write_environment_report()

    print("Loading data", flush=True)
    train = pd.read_csv(TRAIN_PATH)
    layout = pd.read_csv(LAYOUT_PATH)

    feature_sets = {
        "FS-01_operation_only": build_operation_only(train)[0],
        "FS-02_operation_layout": build_operation_with_layout(train, layout)[0],
    }
    splits = build_splits(train)

    results: list[FoldResult] = []
    for feature_set, features in feature_sets.items():
        print(f"\nFeature set: {feature_set} ({features.shape[1]} columns)", flush=True)
        for split_name, folds in splits.items():
            print(f"Split: {split_name}", flush=True)
            results.extend(evaluate_feature_set(train, features, feature_set, split_name, folds))

    write_csv(results)
    write_json(results)
    write_markdown(results)

    print("", flush=True)
    print(f"Wrote {SUMMARY_CSV.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {ENV_TXT.relative_to(PROJECT_ROOT)}", flush=True)
    print("", flush=True)
    print("Summary", flush=True)
    for row in summarize(results):
        print(
            f"- {row['feature_set']} | {row['split']}: "
            f"weighted_mae={row['weighted_mae']:.6f}, "
            f"std={row['std_fold_mae']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
