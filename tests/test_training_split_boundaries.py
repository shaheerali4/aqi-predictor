from unittest.mock import Mock

import pandas as pd

from src import train


def test_training_labels_do_not_reach_the_next_split(monkeypatch):
    horizon = 3
    positions = list(range(60))
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=len(positions)),
            "aqi_lag_1": positions,
            "target_aqi_tplus3": [position + horizon for position in positions],
        }
    )
    model = Mock()
    model.predict.side_effect = lambda x: x["aqi_lag_1"] + horizon
    monkeypatch.setattr(train, "build_models", lambda: {"example": model})
    validation_labels = []

    def evaluate(candidate, x_train, y_train, x_val, y_val):
        assert y_train.max() < x_val["aqi_lag_1"].min()
        validation_labels.extend(y_val.tolist())
        return {"rmse": 0.0, "mae": 0.0, "r2": 1.0}

    monkeypatch.setattr(train, "evaluate_model", evaluate)

    train.train_horizon_model(frame, horizon)

    test_features = model.predict.call_args.args[0]
    test_start = test_features["aqi_lag_1"].min()
    assert max(validation_labels) < test_start
    assert model.fit.call_args.args[1].max() < test_start
