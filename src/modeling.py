from __future__ import annotations

import platform
import sys

import numpy as np

from src.config import RANDOM_STATE


LGBM_BASELINE_PARAMS = {
    "objective": "regression",
    "metric": "mae",
    "n_estimators": 300,
    "learning_rate": 0.07,
    "num_leaves": 63,
    "max_depth": -1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "min_child_samples": 30,
    "force_col_wise": True,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbose": -1,
}


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def package_versions() -> dict[str, str]:
    import lightgbm
    import numpy
    import pandas
    import sklearn

    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit-learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
    }
