import json

import pandas as pd
import pytest

from api import index


@pytest.mark.parametrize(
    ("observations", "expected"),
    [
        (pd.DataFrame({"aqi": [42]}), 42.0),
        (pd.DataFrame({"aqi": [40.5]}), 40.5),
        (pd.DataFrame({"aqi": [float("nan")]}), None),
        (pd.DataFrame({"aqi": [float("inf")]}), None),
        (pd.DataFrame({"aqi": pd.Series([pd.NA], dtype="Float64")}), None),
        (pd.DataFrame({"aqi": []}), None),
    ],
)
def test_cached_aqi_is_a_json_number_or_null(monkeypatch, observations, expected):
    monkeypatch.setattr(
        index, "forecast_three_days", lambda **kwargs: (pd.DataFrame(), observations)
    )

    response = index.forecast(city="Karachi", country="Pakistan", live=False)

    assert json.loads(json.dumps(response, allow_nan=False))["latest_observed_aqi"] == expected
