import numpy as np
import pandas as pd

from scripts.era5_eda import (
    PURGE_DAYS,
    TRAIN_FRACTION,
    VALIDATION_FRACTION,
    _date_split,
    analyze_associations,
    build_feature_frame,
)


def test_weather_predictors_use_only_completed_prior_days():
    dates = pd.date_range("2025-01-01", periods=50, freq="D", name="date")
    satsum = pd.DataFrame(
        {"biomass_2dr_t": np.arange(len(dates), dtype=float)}, index=dates
    )
    era5 = pd.DataFrame(
        {
            "date": dates,
            "u10_mean_ms": np.arange(len(dates), dtype=float) + 100,
        }
    )

    frame, _, era_features = build_feature_frame(satsum, era5)

    assert "era5_u10_mean_ms_lag_1" in era_features
    assert frame.loc[20, "era5_u10_mean_ms_lag_1"] == 119
    assert frame.loc[20, "target_h7"] == 27


def test_feature_frame_does_not_use_future_targets_as_predictors():
    dates = pd.date_range("2025-01-01", periods=50, freq="D", name="date")
    satsum = pd.DataFrame(
        {"biomass_2dr_t": np.arange(len(dates), dtype=float)}, index=dates
    )
    era5 = pd.DataFrame({"date": dates, "tp_total_mm": np.ones(len(dates))})

    frame, satsum_features, era_features = build_feature_frame(satsum, era5)

    predictors = satsum_features + era_features
    assert not any(name.startswith("target_") for name in predictors)


def test_associations_report_shared_seasonality_separately():
    dates = pd.date_range("2025-01-01", periods=730, freq="D")
    seasonal = np.sin(2 * np.pi * dates.day_of_year / 365.25)
    random = np.random.default_rng(42)
    frame = pd.DataFrame(
        {
            "date": dates,
            "weather_lag": seasonal + random.normal(0, 0.1, len(dates)),
        }
    )
    for horizon in range(1, 8):
        frame[f"target_h{horizon}"] = seasonal + random.normal(0, 0.1, len(dates))

    associations, _ = analyze_associations(frame, ["weather_lag"])

    assert associations.loc[0, "spearman_r"] > 0.8
    assert abs(associations.loc[0, "spearman_r_deseasonalized"]) < 0.2


def test_chronological_split_purges_each_boundary():
    dates = pd.Series(pd.date_range("2025-01-01", periods=400, freq="D"))

    split = _date_split(dates)

    assert (split["validation_start"] - split["train_end"]).days > PURGE_DAYS
    assert (split["test_start"] - split["validation_end"]).days > PURGE_DAYS


def test_split_uses_75_15_10_with_purged_chronological_blocks():
    dates = pd.Series(pd.date_range("2025-01-01", periods=623, freq="D"))

    split = _date_split(dates)

    assert split["train_end"] == dates.iloc[
        int(len(dates) * TRAIN_FRACTION) - 1
    ]
    assert split["validation_end"] == dates.iloc[
        int(len(dates) * (TRAIN_FRACTION + VALIDATION_FRACTION)) - 1
    ]
    assert (
        split["train_end"]
        < split["validation_start"]
        <= split["validation_end"]
        < split["test_start"]
        <= split["test_end"]
    )
    assert (split["validation_start"] - split["train_end"]).days > PURGE_DAYS
    assert (split["test_start"] - split["validation_end"]).days > PURGE_DAYS
