from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from src import predict


def test_prediction_selects_requested_country_before_latest(monkeypatch):
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
        "city": ["Springfield", "Springfield"],
        "country": ["A", "B"],
        "pm25": [10, 20],
    })
    store = Mock()
    store.read_features.return_value = frame
    monkeypatch.setattr(predict, "get_feature_store", lambda: store)
    monkeypatch.setattr(predict, "load_config", lambda **kw: SimpleNamespace(city="Springfield", country=kw["country"]))
    result = predict.build_prediction_input("Springfield", "A")
    assert result.iloc[0]["country"] == "A"
    assert result.iloc[0]["pm25"] == 10


def test_prediction_rejects_unmatched_country(monkeypatch):
    frame = pd.DataFrame({"date": ["2026-01-01"], "city": ["Springfield"], "country": ["A"]})
    store = Mock()
    store.read_features.return_value = frame
    monkeypatch.setattr(predict, "get_feature_store", lambda: store)
    monkeypatch.setattr(predict, "load_feature_dataset", lambda: frame)
    monkeypatch.setattr(predict, "load_config", lambda **kw: SimpleNamespace(city="Springfield", country="B"))
    with pytest.raises(RuntimeError, match="location"):
        predict.build_prediction_input("Springfield", "B")
