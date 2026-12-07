from datetime import date

import pandas as pd

from src.data_processing import normalize_openmeteo_air_quality
from src.utils import calculate_aqi


def test_estimates_missing_daily_aqi_without_overwriting_reported_values():
    payload = {
        "hourly": {
            "time": [
                "2024-01-01T00:00",
                "2024-01-01T01:00",
                "2024-01-02T00:00",
                "2024-01-02T01:00",
                "2024-01-03T00:00",
            ],
            "pm2_5": [5.0, 6.0, 20.0, 30.0, None],
            "pm10": [None, None, None, None, None],
            "us_aqi": [100.0, 110.0, None, None, None],
        }
    }

    daily = normalize_openmeteo_air_quality(payload, city="Karachi", country="Pakistan")
    aqi = daily.set_index("date")["aqi"]

    assert aqi.loc[date(2024, 1, 1)] == 105.0
    estimate = calculate_aqi(pm25=25.0)
    assert estimate is not None
    assert aqi.loc[date(2024, 1, 2)] == estimate
    assert pd.isna(aqi.loc[date(2024, 1, 3)])


def test_estimates_aqi_when_provider_omits_the_field():
    payload = {"hourly": {"time": ["2024-01-01T00:00"], "pm2_5": [25.0]}}

    daily = normalize_openmeteo_air_quality(payload, city="Karachi", country="Pakistan")

    estimate = calculate_aqi(pm25=25.0)
    assert estimate is not None
    assert daily["aqi"].tolist() == [estimate]
