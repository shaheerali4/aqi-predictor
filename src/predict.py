from __future__ import annotations

from datetime import timedelta

import pandas as pd

from .config import load_config
from .feature_pipeline import get_feature_columns, get_latest_feature_row, load_feature_dataset
from .feature_store import get_feature_store
from .model_registry import LocalModelRegistry
from .utils import aqi_category, hazardous_alert, setup_logging


logger = setup_logging(__name__)


def _location_rows(frame: pd.DataFrame, city: str, country: str) -> pd.DataFrame:
    if frame.empty or not {"city", "country"}.issubset(frame.columns):
        return frame.iloc[0:0]
    matches = (
        frame["city"].astype("string").str.casefold().eq(city.casefold())
        & frame["country"].astype("string").str.casefold().eq(country.casefold())
    )
    return frame.loc[matches.fillna(False)]


def build_prediction_input(city: str | None = None, country: str | None = None) -> pd.DataFrame:
    config = load_config(city=city, country=country)
    store = get_feature_store()
    history = _location_rows(store.read_features(city=config.city), config.city, config.country)
    if history.empty:
        history = _location_rows(load_feature_dataset(), config.city, config.country)
    latest = get_latest_feature_row(history)
    if latest.empty:
        raise RuntimeError("Model has not been trained yet or no feature data is available for this location.")
    return latest


def forecast_from_latest(latest: pd.DataFrame):
    registry = LocalModelRegistry()
    feature_columns = [column for column in get_feature_columns(latest) if not column.startswith("target_aqi_")]
    if not feature_columns:
        raise RuntimeError("No usable feature columns are available for prediction.")
    row = latest.iloc[-1:]
    forecast_rows = []
    for horizon in (1, 2, 3):
        record = registry.best_record(horizon)
        if record is None:
            raise FileNotFoundError(
                "Model has not been trained yet. Run the training pipeline first."
            )
        model = registry.load_model(record["model_name"], horizon)
        prediction = float(model.predict(row[record["feature_columns"]])[0])
        forecast_date = pd.to_datetime(row["date"].iloc[0]) + timedelta(days=horizon)
        forecast_rows.append(
            {
                "forecast_date": forecast_date.date(),
                "horizon_days": horizon,
                "predicted_aqi": prediction,
                "category": aqi_category(prediction),
                "hazardous_alert": hazardous_alert(prediction),
            }
        )
    return pd.DataFrame(forecast_rows), row


def forecast_three_days(city: str | None = None, country: str | None = None):
    config = load_config(city=city, country=country)
    latest = build_prediction_input(city=config.city, country=config.country)
    return forecast_from_latest(latest)


def main():
    forecast, _ = forecast_three_days()
    print(forecast.to_string(index=False))


if __name__ == "__main__":
    main()
