from __future__ import annotations

from collections.abc import Sequence


def median(values: Sequence[float]) -> float:
    """Return the median of a non-empty sequence."""
    if not values:
        raise ValueError("median requires at least one value")

    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2

    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean of a non-empty sequence."""
    if not values:
        raise ValueError("mean requires at least one value")
    return sum(values) / len(values)


def mae_constant(y_true: Sequence[float], prediction: float) -> float:
    """Return MAE for a constant prediction."""
    if not y_true:
        raise ValueError("mae_constant requires at least one target")
    return sum(abs(value - prediction) for value in y_true) / len(y_true)
