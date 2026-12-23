import pandas as pd

from src import backfill


def test_backfill_requests_both_archives_in_the_configured_timezone(monkeypatch):
    monkeypatch.setenv("CITY_TIMEZONE", "UTC")
    requested_timezones = []

    def air_history(client, **params):
        requested_timezones.append(params["timezone"])
        return {
            "hourly": {
                "time": times,
                "pm2_5": [12] * 30,
                "pm10": [25] * 30,
                "us_aqi": [45] * 30,
            }
        }

    def weather_history(client, **params):
        requested_timezones.append(params["timezone"])
        return {
            "hourly": {
                "time": times,
                "temperature_2m": [26] * 30,
                "relative_humidity_2m": [60] * 30,
                "surface_pressure": [1013] * 30,
                "wind_speed_10m": [8] * 30,
                "wind_direction_10m": [180] * 30,
            }
        }

    times = pd.date_range("2024-01-01", periods=30).strftime("%Y-%m-%dT00:00").tolist()
    monkeypatch.setattr(backfill.OpenMeteoAirQualityClient, "get_archive_hourly", air_history)
    monkeypatch.setattr(backfill.OpenMeteoClient, "get_archive_hourly", weather_history)
    monkeypatch.setattr(backfill, "save_feature_dataset", lambda dataset: None)

    features = backfill.build_backfill_dataset("Karachi", "Pakistan", "2024-01-01", "2024-01-30")

    assert requested_timezones == ["UTC", "UTC"]
    assert features["date"].dt.strftime("%Y-%m-%dT%H:%M").tolist() == times
