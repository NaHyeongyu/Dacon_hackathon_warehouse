from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence


def random_kfold_indices(n_rows: int, n_splits: int, seed: int) -> list[list[int]]:
    """Create row-level random KFold validation indices."""
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")

    indices = list(range(n_rows))
    rng = random.Random(seed)
    rng.shuffle(indices)

    folds = [[] for _ in range(n_splits)]
    for position, index in enumerate(indices):
        folds[position % n_splits].append(index)
    return folds


def group_kfold_indices(groups: Sequence[str], n_splits: int, seed: int) -> list[list[int]]:
    """Create group-aware validation indices using greedy row balancing."""
    if not groups:
        raise ValueError("groups must not be empty")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")

    group_sizes = Counter(groups)
    rng = random.Random(seed)
    group_items = list(group_sizes.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda item: item[1], reverse=True)

    fold_groups: list[set[str]] = [set() for _ in range(n_splits)]
    fold_sizes = [0 for _ in range(n_splits)]

    for group, size in group_items:
        fold_idx = min(range(n_splits), key=lambda idx: (fold_sizes[idx], idx))
        fold_groups[fold_idx].add(group)
        fold_sizes[fold_idx] += size

    folds = [[] for _ in range(n_splits)]
    for index, group in enumerate(groups):
        for fold_idx, validation_groups in enumerate(fold_groups):
            if group in validation_groups:
                folds[fold_idx].append(index)
                break

    return folds
