import pandas as pd
import pytest
from src.data_processing import add_lag_features, add_rolling_features


def test_lags_and_rolls_use_same_location_and_calendar_days():
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"] * 2),
        "city": ["A"] * 4 + ["B"] * 4,
        "country": ["X"] * 8,
        "aqi": [10, 20, 30, 40, 100, 200, 300, 400],
    })
    result = add_rolling_features(add_lag_features(frame, lags=(1,)))
    a = result[(result.city == "A") & (result.date == "2026-01-04")].iloc[0]
    b = result[(result.city == "B") & (result.date == "2026-01-04")].iloc[0]
    assert (a.aqi_lag_1, a.aqi_roll_3, a.aqi_change) == (30, 20, 10)
    assert (b.aqi_lag_1, b.aqi_roll_3, b.aqi_change) == (300, 200, 100)
    assert result[result.date == "2026-01-01"].aqi_lag_1.isna().all()


def test_missing_day_does_not_use_previous_observation():
    frame = pd.DataFrame({"date": ["2026-01-01", "2026-01-03"], "aqi": [10, 30]})
    result = add_lag_features(frame, lags=(1, 2))
    assert pd.isna(result.iloc[1].aqi_lag_1)
    assert result.iloc[1].aqi_lag_2 == 10


def test_nonpositive_lag_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        add_lag_features(pd.DataFrame({"date": ["2026-01-01"], "aqi": [1]}), lags=(0,))
