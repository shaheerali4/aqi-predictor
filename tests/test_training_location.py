from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from src import feature_pipeline, train
from src.feature_store import LocalFeatureStore, merge_feature_rows


def location_frame():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
            "city": ["Springfield", "Springfield", "Riverton"],
            "country": ["Country A", "Country B", "Country A"],
            "aqi": [42, 65, 35],
        }
    )


def test_csv_merges_keep_same_named_cities_separate(tmp_path, monkeypatch):
    store = LocalFeatureStore(tmp_path / "features.csv")
    monkeypatch.setattr(feature_pipeline, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(feature_pipeline, "get_feature_store", lambda: store)

    original = location_frame()
    revised = original.iloc[[0]].assign(aqi=48)
    path = feature_pipeline.save_feature_dataset(original.iloc[:2], merge_existing=True)
    feature_pipeline.save_feature_dataset(revised, merge_existing=True)

    expected = {"Country A": 48, "Country B": 65}
    assert feature_pipeline.load_feature_dataset(path).set_index("country")["aqi"].to_dict() == expected
    assert store.read_features(city="Springfield").set_index("country")["aqi"].to_dict() == expected


def test_csv_merges_still_accept_data_without_a_country_column():
    original = location_frame().iloc[[0]].drop(columns="country")
    revised = original.assign(aqi=48)

    assert merge_feature_rows(original, revised)["aqi"].tolist() == [48]


def test_training_uses_only_requested_location(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(train, "load_feature_dataset", location_frame)
    registry = Mock()
    registry.register.return_value = SimpleNamespace(artifact_path="model.joblib")
    monkeypatch.setattr(train, "LocalModelRegistry", lambda: registry)

    def train_one(frame, horizon):
        assert frame["aqi"].tolist() == [65]
        return "sample", object(), ["aqi_lag_1"], [], {"rmse": 1.0, "mae": 1.0, "r2": 0.0}

    monkeypatch.setattr(train, "train_horizon_model", train_one)

    result = train.train_all_horizons(city="springfield", country=" Country B ")

    assert result["horizon"].tolist() == [1, 2, 3]


def test_training_reports_a_missing_location_before_loading_models(monkeypatch):
    monkeypatch.setattr(train, "load_feature_dataset", location_frame)
    registry = Mock()
    monkeypatch.setattr(train, "LocalModelRegistry", registry)

    with pytest.raises(RuntimeError, match="No feature rows match the requested location"):
        train.train_all_horizons(city="Unknown")

    registry.assert_not_called()
