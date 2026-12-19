import pandas as pd
import pytest

from src.data_processing import normalize_openmeteo_archive


def test_daily_wind_direction_wraps_across_north():
    payload = {
        "hourly": {
            "time": [
                "2024-01-01T00:00", "2024-01-01T01:00",
                "2024-01-02T00:00", "2024-01-02T01:00",
                "2024-01-03T00:00",
            ],
            "temperature_2m": [20, 22, 23, 25, 26],
            "wind_direction_10m": [350, 10, 90, 270, None],
        }
    }

    daily = normalize_openmeteo_archive(payload, city="Karachi", country="Pakistan")

    assert daily["wind_direction"].iloc[0] == pytest.approx(0.0)
    assert daily["temperature"].iloc[0] == 21
    assert daily["wind_direction"].iloc[1:].isna().all()
