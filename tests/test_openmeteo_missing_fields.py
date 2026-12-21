import pandas as pd
import pytest

from src.data_processing import normalize_openmeteo_air_quality, normalize_openmeteo_archive


@pytest.mark.parametrize("normalize", [normalize_openmeteo_air_quality, normalize_openmeteo_archive])
def test_null_hourly_payload_yields_no_observations(normalize):
    assert normalize({"hourly": None}, city="Karachi", country="Pakistan").empty


def test_omitted_weather_fields_keep_the_expected_columns():
    payload = {
        "hourly": {
            "time": ["2024-01-01T00:00", "2024-01-01T01:00"],
            "temperature_2m": [20.0, 22.0],
            "surface_pressure": [None, None],
        }
    }

    daily = normalize_openmeteo_archive(payload, city="Karachi", country="Pakistan")

    assert daily["temperature"].tolist() == [21.0]
    assert daily[["humidity", "pressure", "wind_speed", "wind_direction"]].isna().all().all()
