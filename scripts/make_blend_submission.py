from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SAMPLE_SUBMISSION_PATH, TARGET  # noqa: E402
from src.paths import SUBMISSION_DIR  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports"
REGRESSION_SUBMISSION = SUBMISSION_DIR / "submission_exp003_fs03_lgbm.csv"
L1_SUBMISSION = SUBMISSION_DIR / "submission_exp004_fs03_regression_l1_lgbm.csv"
ROOT_SUBMISSION_PATH = PROJECT_ROOT / "submission.csv"

BLEND_WEIGHT = float(os.environ.get("BLEND_WEIGHT", "0.10"))
if not 0.0 <= BLEND_WEIGHT <= 1.0:
    raise ValueError("BLEND_WEIGHT must be between 0 and 1")

WEIGHT_TAG = f"w{int(round(BLEND_WEIGHT * 100)):03d}"
SUBMISSION_PATH = SUBMISSION_DIR / f"submission_exp005_blend_{WEIGHT_TAG}.csv"
SUMMARY_JSON = REPORT_DIR / f"submission_exp005_blend_{WEIGHT_TAG}_summary.json"
SUMMARY_MD = REPORT_DIR / f"submission_exp005_blend_{WEIGHT_TAG}_summary.md"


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


def main() -> None:
    sample_submission = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    regression = pd.read_csv(REGRESSION_SUBMISSION)
    l1 = pd.read_csv(L1_SUBMISSION)

    if not sample_submission["ID"].equals(regression["ID"]):
        raise ValueError("sample_submission IDs do not match regression submission IDs")
    if not sample_submission["ID"].equals(l1["ID"]):
        raise ValueError("sample_submission IDs do not match L1 submission IDs")

    prediction = (
        (1.0 - BLEND_WEIGHT) * l1[TARGET].to_numpy(dtype=float)
        + BLEND_WEIGHT * regression[TARGET].to_numpy(dtype=float)
    )
    prediction = np.maximum(prediction, 0)

    submission = sample_submission.copy()
    submission[TARGET] = prediction

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    submission.to_csv(SUBMISSION_PATH, index=False, encoding="utf-8")
    submission.to_csv(ROOT_SUBMISSION_PATH, index=False, encoding="utf-8")

    q = quantiles(prediction)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "EXP-005",
        "blend_formula": "(1 - w) * regression_l1 + w * regression",
        "weight_regression": BLEND_WEIGHT,
        "weight_l1": 1.0 - BLEND_WEIGHT,
        "regression_submission": str(REGRESSION_SUBMISSION.relative_to(PROJECT_ROOT)),
        "l1_submission": str(L1_SUBMISSION.relative_to(PROJECT_ROOT)),
        "submission_path": str(SUBMISSION_PATH.relative_to(PROJECT_ROOT)),
        "root_submission_path": str(ROOT_SUBMISSION_PATH.relative_to(PROJECT_ROOT)),
        "prediction_quantiles": q,
        "rows": int(len(submission)),
        "missing_predictions": int(submission[TARGET].isna().sum()),
        "negative_predictions": int((submission[TARGET] < 0).sum()),
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")

    lines = [
        "# Submission EXP-005 Blend Summary",
        "",
        f"- created_at_utc: `{payload['created_at_utc']}`",
        "- blend_formula: `(1 - w) * regression_l1 + w * regression`",
        f"- weight_regression: `{BLEND_WEIGHT:.2f}`",
        f"- weight_l1: `{1.0 - BLEND_WEIGHT:.2f}`",
        f"- submission_path: `{payload['submission_path']}`",
        f"- root_submission_path: `{payload['root_submission_path']}`",
        f"- rows: `{payload['rows']}`",
        f"- missing_predictions: `{payload['missing_predictions']}`",
        f"- negative_predictions: `{payload['negative_predictions']}`",
        "",
        "## Prediction Quantiles",
        "",
        "| min | p01 | p50 | p95 | p99 | max | mean |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| "
        f"{q['min']:.6f} | "
        f"{q['p01']:.6f} | "
        f"{q['p50']:.6f} | "
        f"{q['p95']:.6f} | "
        f"{q['p99']:.6f} | "
        f"{q['max']:.6f} | "
        f"{q['mean']:.6f} |",
    ]
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {SUBMISSION_PATH.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {ROOT_SUBMISSION_PATH.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
