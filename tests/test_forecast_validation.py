from unittest.mock import Mock

import pandas as pd
import pytest

from src import predict


def test_forecast_rejects_missing_features(monkeypatch):
    registry = Mock()
    registry.best_record.return_value = {"model_name": "ridge", "feature_columns": ["missing"]}
    monkeypatch.setattr(predict, "LocalModelRegistry", lambda: registry)
    with pytest.raises(RuntimeError, match="missing features: missing"):
        predict.forecast_from_latest(pd.DataFrame({"date": ["2026-01-01"], "pm25": [10]}))
    registry.load_model.assert_not_called()


def test_forecast_rejects_nonfinite_prediction(monkeypatch):
    registry = Mock()
    registry.best_record.return_value = {"model_name": "ridge", "feature_columns": ["pm25"]}
    registry.load_model.return_value.predict.return_value = [float("nan")]
    monkeypatch.setattr(predict, "LocalModelRegistry", lambda: registry)
    with pytest.raises(RuntimeError, match="non-finite AQI"):
        predict.forecast_from_latest(pd.DataFrame({"date": ["2026-01-01"], "pm25": [10]}))


def test_forecast_rejects_empty_or_undated_rows():
    with pytest.raises(RuntimeError, match="No feature row"):
        predict.forecast_from_latest(pd.DataFrame())
    with pytest.raises(RuntimeError, match="valid forecast date"):
        predict.forecast_from_latest(pd.DataFrame({"date": ["invalid"], "pm25": [10]}))
