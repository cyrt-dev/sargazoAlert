from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from eccodes import (
    codes_get,
    codes_get_array,
    codes_get_values,
    codes_grib_new_from_file,
    codes_is_defined,
    codes_release,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGET_COLUMN = "2-day combined product · 2dr · OFFICIAL daily figure (t)"
TARGET_NAME = "biomass_2dr_t"
REGION_BOUNDS = {"north": 21.5, "west": -90.0, "south": 17.5, "east": -86.0}
HORIZONS = tuple(range(1, 8))
WEATHER_LAGS = (1, 3, 7)
PURGE_DAYS = 7
EXPECTED_HOURS_PER_DAY = 24
TRAIN_FRACTION = 0.75
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.10
VARIABLES = {
    "10u": ("u10_mean_ms", "m s**-1", "instant"),
    "10v": ("v10_mean_ms", "m s**-1", "instant"),
    "msl": ("msl_mean_hpa", "Pa", "instant"),
    "sst": ("sst_mean_c", "K", "instant"),
    "tp": ("tp_total_mm", "m", "accum"),
}
REQUIRED_SHORT_NAMES = set(VARIABLES)
SATSUM_FEATURES = [
    "sat_lag_1",
    "sat_lag_2",
    "sat_lag_7",
    "sat_lag_14",
    "sat_rolling_mean_7",
    "sat_rolling_mean_14",
    "sat_rolling_mean_30",
    "sat_rolling_std_7",
    "sat_diff_1",
    "sat_pct_change_7",
    "doy_sin",
    "doy_cos",
]
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "random_state": 42,
    "n_jobs": 2,
}


def _get(gid: int, key: str, default: object = None) -> object:
    return codes_get(gid, key) if codes_is_defined(gid, key) else default


def _missing_masked_values(gid: int) -> np.ndarray:
    values = np.array(codes_get_values(gid), dtype=float, copy=True)
    missing_value = _get(gid, "missingValue")
    if missing_value is not None:
        values[values == float(missing_value)] = np.nan
    values[~np.isfinite(values)] = np.nan
    return values


def _spatial_mask_and_weights(
    grib_path: Path, bounds: dict[str, float]
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    with grib_path.open("rb") as stream:
        while (gid := codes_grib_new_from_file(stream)) is not None:
            try:
                if _get(gid, "shortName") != "sst":
                    continue
                latitudes = np.asarray(codes_get_array(gid, "latitudes"), dtype=float)
                longitudes = np.asarray(codes_get_array(gid, "longitudes"), dtype=float)
                first_sst = _missing_masked_values(gid)
                ocean_mask = np.isfinite(first_sst)
                region_mask = (
                    (latitudes >= bounds["south"])
                    & (latitudes <= bounds["north"])
                    & (longitudes >= bounds["west"])
                    & (longitudes <= bounds["east"])
                    & ocean_mask
                )
                if not region_mask.any():
                    raise ValueError(
                        f"No ocean grid cells fall inside the requested bounds: {bounds}"
                    )
                weights = np.cos(np.deg2rad(latitudes))
                info = {
                    "grid_type": _get(gid, "gridType"),
                    "grid_nx": _get(gid, "Ni"),
                    "grid_ny": _get(gid, "Nj"),
                    "grid_points": int(len(latitudes)),
                    "grid_lat_min": float(np.min(latitudes)),
                    "grid_lat_max": float(np.max(latitudes)),
                    "grid_lon_min": float(np.min(longitudes)),
                    "grid_lon_max": float(np.max(longitudes)),
                    "grid_resolution_lat_deg": _get(
                        gid, "jDirectionIncrementInDegrees"
                    ),
                    "grid_resolution_lon_deg": _get(
                        gid, "iDirectionIncrementInDegrees"
                    ),
                    "region_bounds_north_west_south_east": [
                        bounds["north"],
                        bounds["west"],
                        bounds["south"],
                        bounds["east"],
                    ],
                    "region_ocean_grid_cells": int(region_mask.sum()),
                }
                return region_mask, weights, info
            finally:
                codes_release(gid)
    raise ValueError(f"No SST message found in GRIB file: {grib_path}")


def read_grib_daily(
    grib_path: Path, bounds: dict[str, float] = REGION_BOUNDS
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Stream GRIB messages and aggregate area-weighted ocean values to UTC days."""
    grib_path = Path(grib_path)
    if not grib_path.is_file():
        raise FileNotFoundError(f"GRIB file not found: {grib_path}")

    region_mask, weights, spatial_info = _spatial_mask_and_weights(grib_path, bounds)
    hourly_records: list[dict[str, object]] = []
    inventory_counts: Counter[tuple[object, ...]] = Counter()
    inventory_dates: dict[tuple[object, ...], list[date]] = defaultdict(list)
    step_ranges: dict[str, set[str]] = defaultdict(set)
    seen_timestamps: set[tuple[str, datetime]] = set()

    with grib_path.open("rb") as stream:
        while (gid := codes_grib_new_from_file(stream)) is not None:
            try:
                short_name = str(_get(gid, "shortName", "unknown"))
                if short_name not in VARIABLES:
                    continue
                variable_name, _, expected_step_type = VARIABLES[short_name]
                step_type = str(_get(gid, "stepType", "unknown"))
                if step_type != expected_step_type:
                    raise ValueError(
                        f"{short_name} has stepType={step_type!r}; "
                        f"expected {expected_step_type!r}"
                    )

                valid_date = int(_get(gid, "validityDate"))
                valid_time = int(_get(gid, "validityTime"))
                if valid_time % 100:
                    raise ValueError(
                        f"Unexpected sub-hourly GRIB validity time: {valid_time}"
                    )
                timestamp = datetime.strptime(
                    f"{valid_date:08d}{valid_time // 100:02d}", "%Y%m%d%H"
                )
                key = (short_name, timestamp)
                if key in seen_timestamps:
                    raise ValueError(
                        f"Duplicate GRIB message for {short_name} at {timestamp}"
                    )
                seen_timestamps.add(key)

                if short_name == "tp":
                    start_step = int(_get(gid, "startStep"))
                    end_step = int(_get(gid, "endStep"))
                    if end_step - start_step != 1:
                        raise ValueError(
                            "Precipitation is not stored as hourly increments: "
                            f"stepRange={_get(gid, 'stepRange')!r} at {timestamp}"
                        )
                    step_ranges[short_name].add(str(_get(gid, "stepRange")))

                values = _missing_masked_values(gid)
                if values.size != region_mask.size:
                    raise ValueError(
                        f"Grid size changed in {short_name} message at {timestamp}"
                    )
                selected = region_mask & np.isfinite(values)
                if selected.any():
                    spatial_mean = float(
                        np.average(values[selected], weights=weights[selected])
                    )
                else:
                    spatial_mean = np.nan

                hourly_records.append(
                    {
                        "timestamp": timestamp,
                        "short_name": short_name,
                        "variable": variable_name,
                        "value": spatial_mean,
                    }
                )

                inventory_key = (
                    short_name,
                    str(_get(gid, "name", "")),
                    str(_get(gid, "units", "")),
                    str(_get(gid, "typeOfLevel", "")),
                    str(_get(gid, "level", "")),
                    step_type,
                    str(_get(gid, "dataType", "")),
                    str(_get(gid, "gridType", "")),
                )
                inventory_counts[inventory_key] += 1
                inventory_dates[inventory_key].append(timestamp.date())
            finally:
                codes_release(gid)

    found = {key[0] for key in inventory_counts}
    missing = sorted(REQUIRED_SHORT_NAMES - found)
    if missing:
        raise ValueError(f"Missing required GRIB variables: {', '.join(missing)}")
    if not hourly_records:
        raise ValueError(f"No supported messages found in GRIB file: {grib_path}")

    inventory_rows = []
    for key, count in inventory_counts.items():
        first_date, last_date = min(inventory_dates[key]), max(inventory_dates[key])
        inventory_rows.append(
            {
                "short_name": key[0],
                "description": key[1],
                "units_in_file": key[2],
                "level_type": key[3],
                "level": key[4],
                "step_type": key[5],
                "data_type": key[6],
                "grid_type": key[7],
                "message_count": count,
                "valid_date_start": first_date.isoformat(),
                "valid_date_end": last_date.isoformat(),
                "step_ranges": ", ".join(sorted(step_ranges.get(key[0], set()))),
            }
        )
    inventory = pd.DataFrame(inventory_rows).sort_values("short_name").reset_index(drop=True)

    hourly = pd.DataFrame(hourly_records)
    hourly["date"] = pd.to_datetime(hourly["timestamp"]).dt.normalize()
    quality_rows = []
    daily_columns: dict[str, pd.Series] = {}
    for short_name, (column, _, _) in VARIABLES.items():
        subset = hourly.loc[hourly["short_name"].eq(short_name)]
        grouped = subset.groupby("date", sort=True)["value"]
        counts = grouped.count()
        message_counts = grouped.size()
        complete = message_counts.eq(EXPECTED_HOURS_PER_DAY) & counts.eq(
            EXPECTED_HOURS_PER_DAY
        )
        if short_name == "tp":
            values = grouped.sum(min_count=EXPECTED_HOURS_PER_DAY).where(complete) * 1000.0
        else:
            values = grouped.mean().where(complete)
        if short_name == "msl":
            values = values / 100.0
        elif short_name == "sst":
            values = values - 273.15
        daily_columns[column] = values
        for day, messages in message_counts.items():
            quality_rows.append(
                {
                    "date": day,
                    "short_name": short_name,
                    "messages_in_day": int(messages),
                    "valid_spatial_means": int(counts.get(day, 0)),
                    "complete_24_hour_day": bool(complete.get(day, False)),
                }
            )

    hourly_components = hourly.loc[
        hourly["short_name"].isin(("10u", "10v"))
    ].pivot(index="timestamp", columns="short_name", values="value")
    hourly_wind_speed = np.hypot(hourly_components["10u"], hourly_components["10v"])
    daily_wind_speed = hourly_wind_speed.groupby(
        pd.to_datetime(hourly_wind_speed.index).normalize()
    ).mean()
    daily = pd.DataFrame(daily_columns).sort_index()
    daily.index.name = "date"
    daily["wind_speed_mean_ms"] = daily_wind_speed
    daily["wind_speed_mean_ms"] = daily["wind_speed_mean_ms"].where(
        daily[["u10_mean_ms", "v10_mean_ms"]].notna().all(axis=1)
    )
    daily = daily.reset_index()
    daily["region"] = "SATsum regional bounding-box approximation"
    quality = pd.DataFrame(quality_rows).sort_values(
        ["date", "short_name"]
    ).reset_index(drop=True)
    return daily, inventory, quality, spatial_info


def load_satsum(satsum_path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    satsum_path = Path(satsum_path)
    if not satsum_path.is_file():
        raise FileNotFoundError(f"SATsum workbook not found: {satsum_path}")
    raw = pd.read_excel(satsum_path, sheet_name="Datos")
    if "Date" not in raw or TARGET_COLUMN not in raw:
        raise ValueError(f"SATsum workbook must contain Date and {TARGET_COLUMN!r}")

    dates = pd.to_datetime(raw["Date"], errors="coerce").dt.normalize()
    target = pd.to_numeric(raw[TARGET_COLUMN], errors="coerce")
    valid = pd.DataFrame({"date": dates, TARGET_NAME: target}).dropna(subset=["date"])
    if valid["date"].duplicated().any():
        raise ValueError("SATsum workbook contains duplicate dates")
    valid = valid.set_index("date").sort_index()
    calendar = pd.date_range(valid.index.min(), valid.index.max(), freq="D", name="date")
    complete = valid.reindex(calendar)
    audit = {
        "rows_with_valid_date": int(len(valid)),
        "date_start": valid.index.min().date().isoformat(),
        "date_end": valid.index.max().date().isoformat(),
        "missing_calendar_dates": int(len(calendar.difference(valid.index))),
        "target_missing_values": int(complete[TARGET_NAME].isna().sum()),
        "target_zero_values": int(complete[TARGET_NAME].eq(0).sum()),
        "target_negative_values": int(complete[TARGET_NAME].lt(0).sum()),
        "target_min": float(complete[TARGET_NAME].min()),
        "target_max": float(complete[TARGET_NAME].max()),
        "target_definition": (
            "SATsum official regional 2dr figure; same-day observation or previous "
            "day where the same-day observation is unavailable, not a 2-day average."
        ),
    }
    return complete, audit


def build_feature_frame(
    satsum: pd.DataFrame, era5_daily: pd.DataFrame
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build future SATsum targets and only issue-time-safe weather predictors."""
    calendar = satsum.index
    frame = pd.DataFrame({"date": calendar, TARGET_NAME: satsum[TARGET_NAME].to_numpy()})
    y = frame[TARGET_NAME].astype(float)
    for lag in (1, 2, 7, 14):
        frame[f"sat_lag_{lag}"] = y.shift(lag)
    for window in (7, 14, 30):
        frame[f"sat_rolling_mean_{window}"] = y.shift(1).rolling(window).mean()
    frame["sat_rolling_std_7"] = y.shift(1).rolling(7).std()
    frame["sat_diff_1"] = y.diff()
    frame["sat_pct_change_7"] = y.pct_change(7, fill_method=None).replace(
        [np.inf, -np.inf], np.nan
    )
    day_of_year = frame["date"].dt.strftime("%j").astype(int)
    frame["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    frame["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    for horizon in HORIZONS:
        frame[f"target_h{horizon}"] = y.shift(-horizon)

    weather_columns = [
        "u10_mean_ms",
        "v10_mean_ms",
        "wind_speed_mean_ms",
        "msl_mean_hpa",
        "sst_mean_c",
        "tp_total_mm",
    ]
    weather_indexed = era5_daily.set_index("date").reindex(calendar)
    era_features = []
    for column in weather_columns:
        if column not in weather_indexed:
            continue
        for lag in WEATHER_LAGS:
            feature = f"era5_{column}_lag_{lag}"
            frame[feature] = weather_indexed[column].shift(lag).to_numpy()
            era_features.append(feature)

    frame["date"] = pd.to_datetime(frame["date"])
    return frame, list(SATSUM_FEATURES), era_features


def analyze_associations(
    frame: pd.DataFrame, era_features: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for feature in era_features:
        for horizon in HORIZONS:
            pairs = frame[[feature, f"target_h{horizon}"]].dropna()
            dates = pd.to_datetime(frame.loc[pairs.index, "date"])
            day_of_year = dates.dt.strftime("%j").astype(int).to_numpy()
            seasonal_design = np.column_stack(
                [
                    np.ones(len(dates)),
                    np.sin(2 * np.pi * day_of_year / 365.25),
                    np.cos(2 * np.pi * day_of_year / 365.25),
                ]
            )
            residuals = []
            for column in (feature, f"target_h{horizon}"):
                values = pairs[column].to_numpy(dtype=float)
                coefficients = np.linalg.lstsq(seasonal_design, values, rcond=None)[0]
                residuals.append(values - seasonal_design @ coefficients)
            rows.append(
                {
                    "feature": feature,
                    "horizon": horizon,
                    "pearson_r": pairs[feature].corr(
                        pairs[f"target_h{horizon}"], method="pearson"
                    ),
                    "spearman_r": pairs[feature].corr(
                        pairs[f"target_h{horizon}"], method="spearman"
                    ),
                    "pearson_r_deseasonalized": pd.Series(residuals[0]).corr(
                        pd.Series(residuals[1]), method="pearson"
                    ),
                    "spearman_r_deseasonalized": pd.Series(residuals[0]).corr(
                        pd.Series(residuals[1]), method="spearman"
                    ),
                    "n": int(len(pairs)),
                }
            )
    associations = pd.DataFrame(rows)
    predictor_correlations = frame[era_features].corr(method="spearman")
    return associations, predictor_correlations


def _date_split(dates: pd.Series) -> dict[str, pd.Timestamp]:
    unique_dates = pd.DatetimeIndex(pd.to_datetime(dates).sort_values().unique())
    if len(unique_dates) < 120:
        raise ValueError(
            f"Only {len(unique_dates)} complete dates remain; "
            "at least 120 are required for the planned temporal split."
        )
    train_end_index = int(len(unique_dates) * TRAIN_FRACTION) - 1
    validation_end_index = (
        int(len(unique_dates) * (TRAIN_FRACTION + VALIDATION_FRACTION)) - 1
    )
    train_end = unique_dates[train_end_index]
    validation_start = train_end + pd.Timedelta(days=PURGE_DAYS + 1)
    validation_end = unique_dates[validation_end_index]
    test_start = validation_end + pd.Timedelta(days=PURGE_DAYS + 1)
    test_end = unique_dates[-1]
    if validation_start > validation_end or test_start > test_end:
        raise ValueError("Not enough dates remain after chronological purge windows")
    return {
        "train_end": train_end,
        "validation_start": validation_start,
        "validation_end": validation_end,
        "test_start": test_start,
        "test_end": test_end,
    }


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "n": int(len(y_true)),
    }


def _fit_xgb(
    data: pd.DataFrame,
    features: list[str],
    target: str,
    split: dict[str, pd.Timestamp],
) -> tuple[np.ndarray, str, float, int]:
    from xgboost import XGBRegressor

    train_mask = data["date"] <= split["train_end"]
    validation_mask = data["date"].between(
        split["validation_start"], split["validation_end"]
    )
    test_mask = data["date"].between(split["test_start"], split["test_end"])
    train_x, train_y = data.loc[train_mask, features], data.loc[train_mask, target]
    validation_x = data.loc[validation_mask, features]
    validation_y = data.loc[validation_mask, target]
    test_x = data.loc[test_mask, features]
    test_y = data.loc[test_mask, target]
    if min(len(train_x), len(validation_x), len(test_x)) == 0:
        raise ValueError(f"Empty train/validation/test set for {target}")

    candidates: dict[str, tuple[float, bool]] = {}
    for transform in (False, True):
        model = XGBRegressor(**XGB_PARAMS)
        if transform:
            model.fit(train_x, np.log1p(train_y.clip(lower=0)))
            validation_prediction = np.expm1(model.predict(validation_x))
            name = "log1p"
        else:
            model.fit(train_x, train_y)
            validation_prediction = model.predict(validation_x)
            name = "direct"
        validation_prediction = np.clip(validation_prediction, 0, None)
        candidates[name] = (
            float(mean_absolute_error(validation_y, validation_prediction)),
            transform,
        )

    selected_transform = min(candidates, key=lambda name: candidates[name][0])
    validation_mae, use_log = candidates[selected_transform]
    train_validation_mask = train_mask | validation_mask
    train_validation_x = data.loc[train_validation_mask, features]
    train_validation_y = data.loc[train_validation_mask, target]
    final_model = XGBRegressor(**XGB_PARAMS)
    if use_log:
        final_model.fit(train_validation_x, np.log1p(train_validation_y.clip(lower=0)))
        prediction = np.expm1(final_model.predict(test_x))
    else:
        final_model.fit(train_validation_x, train_validation_y)
        prediction = final_model.predict(test_x)
    prediction = np.clip(prediction, 0, None)
    return prediction, selected_transform, validation_mae, int(len(test_y))


def compare_models(
    frame: pd.DataFrame,
    satsum_features: list[str],
    era_features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    required = satsum_features + era_features + [
        TARGET_NAME,
        *(f"target_h{h}" for h in HORIZONS),
    ]
    usable = frame.dropna(subset=required).copy().reset_index(drop=True)
    if usable.empty:
        raise ValueError("No complete SATsum/ERA5 rows available for model comparison")
    split = _date_split(usable["date"])
    split_masks = {
        "train": usable["date"] <= split["train_end"],
        "validation": usable["date"].between(
            split["validation_start"], split["validation_end"]
        ),
        "test": usable["date"].between(split["test_start"], split["test_end"]),
    }
    model_features = {
        "satsum_only": satsum_features,
        "satsum_plus_era5": satsum_features + era_features,
    }
    rows = []
    for horizon in HORIZONS:
        target = f"target_h{horizon}"
        test = usable.loc[split_masks["test"]]
        persistence_metrics = _metrics(
            test[target].to_numpy(), test[TARGET_NAME].to_numpy()
        )
        rows.append(
            {
                "model": "persistence",
                "horizon": horizon,
                **persistence_metrics,
                "validation_mae": np.nan,
                "transform": "none",
            }
        )
        for model_name, feature_columns in model_features.items():
            prediction, transform, validation_mae, expected_test_n = _fit_xgb(
                usable, feature_columns, target, split
            )
            metrics = _metrics(test[target].to_numpy(), prediction)
            if metrics["n"] != expected_test_n:
                raise AssertionError("Model prediction count differs from test labels")
            rows.append(
                {
                    "model": model_name,
                    "horizon": horizon,
                    **metrics,
                    "validation_mae": validation_mae,
                    "transform": transform,
                }
            )
    metrics = pd.DataFrame(rows)
    comparison = metrics.pivot(
        index="horizon", columns="model", values=["mae", "rmse", "r2", "n"]
    )
    comparison.columns = [f"{metric}_{model}" for metric, model in comparison.columns]
    comparison = comparison.reset_index()
    comparison["mae_reduction_era5_vs_satsum_only"] = (
        comparison["mae_satsum_only"] - comparison["mae_satsum_plus_era5"]
    )
    comparison["mae_reduction_pct_era5_vs_satsum_only"] = (
        100
        * comparison["mae_reduction_era5_vs_satsum_only"]
        / comparison["mae_satsum_only"].replace(0, np.nan)
    )
    split_info = {
        **{key: value.date().isoformat() for key, value in split.items()},
        "train_fraction": TRAIN_FRACTION,
        "validation_fraction": VALIDATION_FRACTION,
        "test_fraction": TEST_FRACTION,
        "purge_days": PURGE_DAYS,
        "train_rows": int(split_masks["train"].sum()),
        "validation_rows": int(split_masks["validation"].sum()),
        "test_rows": int(split_masks["test"].sum()),
        "complete_rows": int(len(usable)),
        "complete_date_start": usable["date"].min().date().isoformat(),
        "complete_date_end": usable["date"].max().date().isoformat(),
        "interpretation": (
            "The ERA5 overlap is about 1.9 years. Model scores are exploratory and "
            "must not be treated as conclusive evidence of operational improvement."
        ),
    }
    return metrics, comparison, split_info


def _save_heatmap(
    matrix: pd.DataFrame,
    title: str,
    path: Path,
    *,
    vmin: float = -1,
    vmax: float = 1,
    xlabel_rotation: int = 0,
) -> None:
    width = max(10, len(matrix.columns) * 0.8)
    height = max(6, len(matrix.index) * 0.35)
    fig, axis = plt.subplots(figsize=(width, height))
    image = axis.imshow(matrix.to_numpy(dtype=float), cmap="coolwarm", vmin=vmin, vmax=vmax, aspect="auto")
    axis.set_xticks(np.arange(len(matrix.columns)), labels=matrix.columns)
    axis.set_yticks(np.arange(len(matrix.index)), labels=matrix.index)
    axis.tick_params(axis="x", labelrotation=xlabel_rotation)
    axis.set_title(title)
    fig.colorbar(image, ax=axis, label="Correlation")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_analysis(
    grib_path: Path,
    satsum_path: Path,
    output_root: Path,
) -> dict[str, object]:
    output_root = Path(output_root)
    metrics_dir = output_root / "metrics"
    figures_dir = output_root / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    era5_daily, inventory, era5_quality, spatial_info = read_grib_daily(grib_path)
    satsum, satsum_audit = load_satsum(satsum_path)
    frame, satsum_features, era_features = build_feature_frame(satsum, era5_daily)
    associations, predictor_correlations = analyze_associations(frame, era_features)
    model_metrics, model_comparison, split_info = compare_models(
        frame, satsum_features, era_features
    )

    date_start = max(satsum.index.min(), pd.to_datetime(era5_daily["date"]).min())
    date_end = min(
        satsum.index.max() - pd.Timedelta(days=max(HORIZONS)),
        pd.to_datetime(era5_daily["date"]).max(),
    )
    common_target_dates = satsum.loc[date_start:date_end, TARGET_NAME]
    summary = {
        "source_grib": str(Path(grib_path).resolve()),
        "source_satsum": str(Path(satsum_path).resolve()),
        "grib_size_bytes": Path(grib_path).stat().st_size,
        "satsum_audit": satsum_audit,
        "spatial_selection": spatial_info,
        "era5_valid_date_start": pd.to_datetime(era5_daily["date"]).min().date().isoformat(),
        "era5_valid_date_end": pd.to_datetime(era5_daily["date"]).max().date().isoformat(),
        "era5_daily_rows": int(len(era5_daily)),
        "era5_incomplete_days": int(
            era5_quality.loc[~era5_quality["complete_24_hour_day"]]
            ["date"]
            .nunique()
        ),
        "satsum_era5_overlap_start": date_start.date().isoformat(),
        "satsum_era5_overlap_end_for_all_horizons": date_end.date().isoformat(),
        "satsum_era5_overlap_target_rows": int(common_target_dates.notna().sum()),
        "era5_feature_count": len(era_features),
        "model_split": split_info,
        "limitations": [
            "The regional bounding box is an approximation, not the SATsum EEZ polygon.",
            "ERA5 is historical reanalysis, not a forecast feed available operationally.",
            "All weather predictors are shifted to at least the previous completed UTC day.",
            "Correlations are exploratory associations, not causal effects.",
            "The model comparison uses only about 1.9 years of ERA5 overlap.",
            "Results apply to the regional SATsum 2dr satellite product, not beach arrivals.",
        ],
    }

    inventory.to_csv(metrics_dir / "era5_grib_inventory.csv", index=False)
    era5_daily.to_csv(metrics_dir / "era5_daily_region_features.csv", index=False)
    era5_quality.to_csv(metrics_dir / "era5_hourly_coverage.csv", index=False)
    associations.to_csv(metrics_dir / "era5_target_associations.csv", index=False)
    predictor_correlations.to_csv(
        metrics_dir / "era5_predictor_correlations_spearman.csv"
    )
    model_metrics.to_csv(metrics_dir / "era5_model_ablation.csv", index=False)
    model_comparison.to_csv(
        metrics_dir / "era5_model_comparison_by_horizon.csv", index=False
    )
    (metrics_dir / "era5_eda_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    association_matrix = associations.pivot(
        index="feature", columns="horizon", values="spearman_r"
    )
    association_matrix.columns = [f"D+{h}" for h in association_matrix.columns]
    _save_heatmap(
        association_matrix,
        "ERA5 predictors vs. future SATsum biomass (Spearman)",
        figures_dir / "era5_target_associations_spearman.png",
    )
    deseasonalized_matrix = associations.pivot(
        index="feature", columns="horizon", values="spearman_r_deseasonalized"
    )
    deseasonalized_matrix.columns = [f"D+{h}" for h in deseasonalized_matrix.columns]
    _save_heatmap(
        deseasonalized_matrix,
        "ERA5 predictors vs. future SATsum biomass (seasonally adjusted Spearman)",
        figures_dir / "era5_target_associations_spearman_deseasonalized.png",
    )
    _save_heatmap(
        predictor_correlations,
        "ERA5 predictor redundancy (Spearman)",
        figures_dir / "era5_predictor_correlations_spearman.png",
        xlabel_rotation=90,
    )

    fig, axis = plt.subplots(figsize=(10, 5))
    axis.plot(
        model_comparison["horizon"],
        model_comparison["mae_persistence"],
        marker="o",
        label="Persistence",
    )
    axis.plot(
        model_comparison["horizon"],
        model_comparison["mae_satsum_only"],
        marker="o",
        label="SATsum only",
    )
    axis.plot(
        model_comparison["horizon"],
        model_comparison["mae_satsum_plus_era5"],
        marker="o",
        label="SATsum + ERA5",
    )
    axis.set(
        xlabel="Forecast horizon (days)",
        ylabel="Test MAE (tonnes)",
        title="Temporal holdout comparison; common ERA5 dates only",
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "era5_model_comparison_mae.png", dpi=150)
    plt.close(fig)

    return {
        "summary": summary,
        "inventory": inventory,
        "era5_daily": era5_daily,
        "era5_quality": era5_quality,
        "associations": associations,
        "predictor_correlations": predictor_correlations,
        "model_metrics": model_metrics,
        "model_comparison": model_comparison,
    }
