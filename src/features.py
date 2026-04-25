from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.config import ID_COLS, LAYOUT_KEY, TARGET


def operation_feature_columns(data: pd.DataFrame) -> list[str]:
    """Return train/test common operation features, excluding IDs and target."""
    excluded = set(ID_COLS) | {TARGET}
    return [column for column in data.columns if column not in excluded]


def build_operation_only(
    data: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build FS-01: operation features only."""
    selected_cols = list(feature_cols) if feature_cols is not None else operation_feature_columns(data)
    missing = sorted(set(selected_cols) - set(data.columns))
    if missing:
        raise ValueError(f"Missing operation feature columns: {missing}")
    return data[selected_cols].copy(), selected_cols


def build_operation_with_layout(
    data: pd.DataFrame,
    layout: pd.DataFrame,
    operation_cols: Sequence[str] | None = None,
    feature_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build FS-02: operation features plus layout structure features."""
    selected_operation_cols = (
        list(operation_cols) if operation_cols is not None else operation_feature_columns(data)
    )
    missing = sorted(set(selected_operation_cols) - set(data.columns))
    if missing:
        raise ValueError(f"Missing operation feature columns: {missing}")

    layout_cols = [column for column in layout.columns if column != LAYOUT_KEY]
    merged = data[[LAYOUT_KEY, *selected_operation_cols]].merge(
        layout,
        on=LAYOUT_KEY,
        how="left",
        validate="many_to_one",
    )

    if merged[layout_cols].isna().all(axis=1).any():
        raise ValueError("At least one row failed to receive layout_info features")

    features = merged.drop(columns=[LAYOUT_KEY])
    features = pd.get_dummies(features, columns=["layout_type"], dummy_na=False, dtype="int8")

    if feature_columns is not None:
        selected_feature_columns = list(feature_columns)
        for column in selected_feature_columns:
            if column not in features.columns:
                features[column] = 0
        features = features[selected_feature_columns]

    return features, list(features.columns)


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Return numerator / denominator, using NaN for zero denominators."""
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def add_queue_ratio_features(features: pd.DataFrame) -> pd.DataFrame:
    """Add EXP-003 queue-pressure ratio and interaction features."""
    enriched = features.copy()

    enriched["orders_per_active_robot"] = safe_divide(
        enriched["order_inflow_15m"],
        enriched["robot_active"],
    )
    enriched["orders_per_total_robot"] = safe_divide(
        enriched["order_inflow_15m"],
        enriched["robot_total"],
    )
    enriched["orders_per_pack_station"] = safe_divide(
        enriched["order_inflow_15m"],
        enriched["pack_station_count"],
    )
    enriched["charge_queue_per_charger"] = safe_divide(
        enriched["charge_queue_length"],
        enriched["charger_count"],
    )
    enriched["charging_robot_ratio"] = safe_divide(
        enriched["robot_charging"],
        enriched["robot_total"],
    )
    enriched["active_robot_ratio"] = safe_divide(
        enriched["robot_active"],
        enriched["robot_total"],
    )
    enriched["staff_per_order"] = safe_divide(
        enriched["staff_on_floor"],
        enriched["order_inflow_15m"],
    )
    enriched["congestion_trip"] = enriched["congestion_score"] * enriched["avg_trip_distance"]
    enriched["battery_pressure"] = (
        enriched["low_battery_ratio"] * enriched["robot_utilization"]
    )
    enriched["dock_pressure"] = enriched["order_inflow_15m"] * enriched["loading_dock_util"]
    enriched["pack_pressure"] = enriched["order_inflow_15m"] * enriched["pack_utilization"]
    enriched["urgent_congestion_pressure"] = (
        enriched["urgent_order_ratio"] * enriched["congestion_score"]
    )
    enriched["blocked_intersection_pressure"] = (
        enriched["blocked_path_15m"] * enriched["intersection_wait_time_avg"]
    )

    return enriched


SCENARIO_CONTEXT_COLUMNS = (
    "order_inflow_15m",
    "unique_sku_15m",
    "urgent_order_ratio",
    "robot_active",
    "robot_idle",
    "robot_charging",
    "robot_utilization",
    "low_battery_ratio",
    "charge_queue_length",
    "avg_charge_wait",
    "congestion_score",
    "max_zone_density",
    "blocked_path_15m",
    "near_collision_15m",
    "fault_count_15m",
    "avg_recovery_time",
    "pack_utilization",
    "loading_dock_util",
    "staff_on_floor",
    "label_print_queue",
    "wms_response_time_ms",
    "scanner_error_rate",
    "network_latency_ms",
    "intersection_wait_time_avg",
    "outbound_truck_wait_min",
    "backorder_ratio",
    "orders_per_active_robot",
    "charge_queue_per_charger",
    "congestion_trip",
    "battery_pressure",
    "dock_pressure",
    "pack_pressure",
    "urgent_congestion_pressure",
    "blocked_intersection_pressure",
)

SCENARIO_CONTEXT_CORE_COLUMNS = (
    "order_inflow_15m",
    "unique_sku_15m",
    "urgent_order_ratio",
    "robot_active",
    "robot_utilization",
    "low_battery_ratio",
    "charge_queue_length",
    "avg_charge_wait",
    "congestion_score",
    "blocked_path_15m",
    "fault_count_15m",
    "pack_utilization",
    "loading_dock_util",
    "orders_per_active_robot",
    "pack_pressure",
)


def add_scenario_time_context_features(
    features: pd.DataFrame,
    scenario_ids: pd.Series,
    context_columns: Sequence[str] | None = None,
    rolling_windows: Sequence[int] = (3,),
    include_lag: bool = True,
    include_diff: bool = True,
    include_rolling: bool = True,
    include_expanding: bool = True,
) -> pd.DataFrame:
    """Add current/past-only scenario sequence features for FS-04."""
    base = features.reset_index(drop=True)
    groups = scenario_ids.reset_index(drop=True).astype(str)

    if len(groups) != len(base):
        raise ValueError("scenario_ids length does not match feature rows")

    grouped_scenarios = groups.groupby(groups, sort=False)
    time_idx = grouped_scenarios.cumcount()
    scenario_sizes = grouped_scenarios.transform("size")
    remaining_slots = scenario_sizes - 1 - time_idx
    context_features: dict[str, pd.Series] = {}

    context_features["scenario_time_idx"] = time_idx.astype("int16")
    context_features["scenario_elapsed_minutes"] = (time_idx * 15).astype("int16")
    context_features["scenario_time_remaining"] = remaining_slots.astype("int16")
    context_features["scenario_remaining_minutes"] = (remaining_slots * 15).astype("int16")
    context_features["scenario_time_progress"] = safe_divide(
        time_idx.astype(float),
        (scenario_sizes - 1).astype(float),
    ).fillna(0.0)

    selected_context_columns = (
        list(context_columns) if context_columns is not None else list(SCENARIO_CONTEXT_COLUMNS)
    )
    valid_context_columns = [
        column
        for column in selected_context_columns
        if column in base.columns and pd.api.types.is_numeric_dtype(base[column])
    ]

    for column in valid_context_columns:
        grouped_values = base[column].groupby(groups, sort=False)
        if include_lag or include_diff:
            lag1 = grouped_values.shift(1)
            if include_lag:
                context_features[f"{column}_lag1"] = lag1
            if include_diff:
                context_features[f"{column}_diff_lag1"] = base[column] - lag1

        if include_rolling:
            for window in rolling_windows:
                context_features[f"{column}_rolling{window}_mean"] = grouped_values.transform(
                    lambda values, window=window: values.rolling(
                        window=window,
                        min_periods=1,
                    ).mean()
                )
                context_features[f"{column}_rolling{window}_max"] = grouped_values.transform(
                    lambda values, window=window: values.rolling(
                        window=window,
                        min_periods=1,
                    ).max()
                )

        if include_expanding:
            context_features[f"{column}_expanding_mean"] = grouped_values.transform(
                lambda values: values.expanding(min_periods=1).mean()
            )
            context_features[f"{column}_expanding_max"] = grouped_values.transform(
                lambda values: values.expanding(min_periods=1).max()
            )

    return pd.concat([base.copy(), pd.DataFrame(context_features, index=base.index)], axis=1)


def build_operation_with_layout_queue(
    data: pd.DataFrame,
    layout: pd.DataFrame,
    operation_cols: Sequence[str] | None = None,
    feature_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build FS-03: FS-02 plus queue-pressure ratio features."""
    base_features, _ = build_operation_with_layout(
        data=data,
        layout=layout,
        operation_cols=operation_cols,
    )
    features = add_queue_ratio_features(base_features)

    if feature_columns is not None:
        selected_feature_columns = list(feature_columns)
        for column in selected_feature_columns:
            if column not in features.columns:
                features[column] = 0
        features = features[selected_feature_columns]

    return features, list(features.columns)


def build_operation_with_layout_queue_time_context(
    data: pd.DataFrame,
    layout: pd.DataFrame,
    operation_cols: Sequence[str] | None = None,
    feature_columns: Sequence[str] | None = None,
    context_columns: Sequence[str] | None = None,
    rolling_windows: Sequence[int] = (3,),
    include_lag: bool = True,
    include_diff: bool = True,
    include_rolling: bool = True,
    include_expanding: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Build FS-04: FS-03 plus current/past-only scenario time context."""
    if "scenario_id" not in data.columns:
        raise ValueError("scenario_id is required for FS-04 time context features")

    base_features, _ = build_operation_with_layout_queue(
        data=data,
        layout=layout,
        operation_cols=operation_cols,
    )
    features = add_scenario_time_context_features(
        features=base_features,
        scenario_ids=data["scenario_id"],
        context_columns=context_columns,
        rolling_windows=rolling_windows,
        include_lag=include_lag,
        include_diff=include_diff,
        include_rolling=include_rolling,
        include_expanding=include_expanding,
    )

    if feature_columns is not None:
        selected_feature_columns = list(feature_columns)
        for column in selected_feature_columns:
            if column not in features.columns:
                features[column] = 0
        features = features[selected_feature_columns]

    return features, list(features.columns)
