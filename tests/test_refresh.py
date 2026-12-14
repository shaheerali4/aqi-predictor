from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from src import refresh


class FixedDate(date):
    @classmethod
    def today(cls):
        return date(2026, 1, 1)


class FixedDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 1, 1, 21, 30, tzinfo=timezone.utc).astimezone(tz)


@pytest.mark.parametrize(
    ("city_timezone", "start", "end"),
    [
        ("Asia/Karachi", date(2025, 12, 25), date(2026, 1, 1)),
        ("UTC", date(2025, 12, 24), date(2025, 12, 31)),
        ("auto", date(2025, 12, 24), date(2025, 12, 31)),
    ],
)
def test_refresh_uses_the_city_date_for_archive_requests(monkeypatch, city_timezone, start, end):
    config = SimpleNamespace(
        city="Karachi", country="Pakistan", latitude=24.86, longitude=67.00,
        timezone=city_timezone,
    )
    monkeypatch.setattr(refresh, "load_config", lambda **kwargs: config)
    monkeypatch.setattr(refresh, "date", FixedDate)
    monkeypatch.setattr(refresh, "datetime", FixedDateTime, raising=False)

    air_client, weather_client, forecast_client = Mock(), Mock(), Mock()
    monkeypatch.setattr(refresh, "OpenMeteoAirQualityClient", lambda: air_client)
    monkeypatch.setattr(refresh, "OpenMeteoClient", lambda: weather_client)
    monkeypatch.setattr(refresh, "OpenMeteoForecastClient", lambda: forecast_client)

    sample = pd.DataFrame({"date": [date(2026, 1, 1)], "city": ["Karachi"], "country": ["Pakistan"]})
    monkeypatch.setattr(refresh, "normalize_openmeteo_air_quality", lambda *args, **kwargs: sample)
    monkeypatch.setattr(refresh, "normalize_openmeteo_archive", lambda *args, **kwargs: sample)
    monkeypatch.setattr(refresh, "build_feature_dataset", lambda pollution, weather: pollution)

    refresh.refresh_recent_data(city="Karachi", days=8, persist=False)

    for client in (air_client, weather_client):
        client.get_archive_hourly.assert_called_once_with(
            latitude=config.latitude,
            longitude=config.longitude,
            start_date=start,
            end_date=end,
            timezone=city_timezone,
        )
