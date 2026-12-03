import pandas as pd

from src import model_registry
from src.feature_store import LocalFeatureStore


def test_local_feature_store_roundtrip(tmp_path):
    store = LocalFeatureStore(storage_path=tmp_path / "features.csv")
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01"]),
            "city": ["Karachi"],
            "country": ["Pakistan"],
            "aqi": [42.0],
        }
    )
    store.write_features(frame)
    latest = store.latest_features("Karachi")
    assert len(latest) == 1
    assert latest.iloc[0]["aqi"] == 42.0


def test_best_model_skips_missing_artifacts(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    monkeypatch.setattr(model_registry, "MODELS_DIR", models_dir)
    registry = model_registry.LocalModelRegistry(registry_dir=tmp_path / "registry")

    registry.register("best", "best", 1, {"rmse": 1.0}, ["aqi_lag_1"])
    registry.register("fallback", "fallback", 1, {"rmse": 2.0}, ["aqi_lag_1"])
    registry.register("other horizon", "other", 2, {"rmse": 0.5}, ["aqi_lag_1"])

    assert registry.best_record(1)["model_name"] == "best"

    (models_dir / "best_h1.joblib").unlink()

    record = registry.best_record(1)
    assert record["model_name"] == "fallback"
    assert registry.load_model(record["model_name"], 1) == "fallback"

    (models_dir / "fallback_h1.joblib").unlink()

    assert registry.best_record(1) is None
