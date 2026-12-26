import pytest

from src import refresh


@pytest.mark.parametrize(
    ("pollution", "weather", "missing_source"),
    [(False, True, "air-quality"), (True, False, "weather"), (True, True, None)],
)
def test_refresh_requires_observations_from_both_sources(
    monkeypatch, pollution, weather, missing_source
):
    timestamp = "2024-01-01T00:00"
    air_payload = {"hourly": {"time": [timestamp], "us_aqi": [45]}} if pollution else {}
    weather_payload = (
        {
            "hourly": {
                "time": [timestamp],
                "temperature_2m": [18],
                "relative_humidity_2m": [50],
                "surface_pressure": [1015],
                "wind_speed_10m": [6],
                "wind_direction_10m": [90],
            }
        }
        if weather
        else {}
    )
    monkeypatch.setattr(
        refresh.OpenMeteoAirQualityClient, "get_archive_hourly", lambda *a, **kw: air_payload
    )
    monkeypatch.setattr(
        refresh.OpenMeteoClient, "get_archive_hourly", lambda *a, **kw: weather_payload
    )
    monkeypatch.setattr(
        refresh.OpenMeteoAirQualityClient, "get_forecast_hourly", lambda *a, **kw: {}
    )
    monkeypatch.setattr(
        refresh.OpenMeteoForecastClient, "get_forecast_hourly", lambda *a, **kw: {}
    )
    writes = []
    monkeypatch.setattr(refresh, "save_feature_dataset", lambda frame, **kwargs: writes.append(frame))

    if missing_source:
        with pytest.raises(RuntimeError, match=f"no {missing_source} observations"):
            refresh.refresh_recent_data(city="Karachi", country="Pakistan")
    else:
        result = refresh.refresh_recent_data(city="Karachi", country="Pakistan", persist=False)
        assert result[["aqi", "temperature"]].values.tolist() == [[45.0, 18.0]]
    assert writes == []
