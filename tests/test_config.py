import pytest

from src.config import resolve_city_config


@pytest.mark.parametrize("city", ["karachi", " KARACHI ", "Karachi"])
def test_resolve_city_config_normalizes_preset_names(monkeypatch, city):
    monkeypatch.delenv("CITY_LATITUDE", raising=False)
    monkeypatch.delenv("CITY_LONGITUDE", raising=False)
    monkeypatch.delenv("CITY_TIMEZONE", raising=False)

    config = resolve_city_config(city=city)

    assert config.city == "Karachi"
    assert config.country == "Pakistan"
    assert config.latitude == pytest.approx(24.8607)
    assert config.longitude == pytest.approx(67.0011)
    assert config.timezone == "Asia/Karachi"


@pytest.mark.parametrize(
    ("setting", "invalid"),
    [
        ("CITY_LATITUDE", "90.01"),
        ("CITY_LATITUDE", "nan"),
        ("CITY_LATITUDE", "north"),
        ("CITY_LONGITUDE", "-180.01"),
        ("CITY_LONGITUDE", "inf"),
    ],
)
def test_resolve_city_config_rejects_invalid_coordinates(monkeypatch, setting, invalid):
    monkeypatch.setenv("CITY_LATITUDE", "0")
    monkeypatch.setenv("CITY_LONGITUDE", "0")
    monkeypatch.setenv(setting, invalid)

    with pytest.raises(ValueError, match=f"Set {setting} to a number between"):
        resolve_city_config(city="Karachi")


def test_custom_city_accepts_valid_coordinates_at_the_limits(monkeypatch):
    monkeypatch.setenv("CITY_LATITUDE", "-90")
    monkeypatch.setenv("CITY_LONGITUDE", "180")

    config = resolve_city_config(city="Demo City")

    assert (config.latitude, config.longitude) == (-90.0, 180.0)
