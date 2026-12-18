from datetime import date
from unittest.mock import Mock

import pandas as pd
import pytest

from src import predict


def test_forecast_uses_newest_observation_even_when_rows_arrive_out_of_order(monkeypatch):
    features = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-08", None, "2024-01-07"]),
            "aqi_lag_1": [47.0, 99.0, 32.0],
        }
    )
    registry = Mock()
    registry.best_record.return_value = {"model_name": "sample", "feature_columns": ["aqi_lag_1"]}
    registry.load_model.return_value.predict.side_effect = lambda frame: frame["aqi_lag_1"].to_numpy()
    monkeypatch.setattr(predict, "LocalModelRegistry", lambda: registry)

    forecast, observation = predict.forecast_from_latest(features)

    assert observation["date"].iloc[0].date() == date(2024, 1, 8)
    assert forecast["forecast_date"].tolist() == [date(2024, 1, day) for day in (9, 10, 11)]
    assert forecast["predicted_aqi"].tolist() == [47.0, 47.0, 47.0]


def test_forecast_reports_when_all_observations_are_undated(monkeypatch):
    features = pd.DataFrame({"date": pd.to_datetime([None]), "aqi_lag_1": [47.0]})
    registry = Mock()
    monkeypatch.setattr(predict, "LocalModelRegistry", registry)

    with pytest.raises(RuntimeError, match="No dated observations"):
        predict.forecast_from_latest(features)

    registry.assert_not_called()
