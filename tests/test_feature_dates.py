import pandas as pd
import pytest

from src.feature_pipeline import get_latest_feature_row, load_feature_dataset
from src.feature_store import LocalFeatureStore


@pytest.mark.parametrize(
    ("dates", "expected_values"),
    [
        (["2024-01-03", None, "2024-01-01"], [42.0]),
        ([None, None, None], []),
    ],
)
def test_latest_features_skip_rows_without_dates(tmp_path, dates, expected_values):
    path = tmp_path / "features.csv"
    data = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "city": ["Karachi"] * 3,
            "country": ["Pakistan"] * 3,
            "aqi": [42.0, 99.0, 30.0],
        }
    )
    data.to_csv(path, index=False)

    store = LocalFeatureStore(storage_path=path)
    assert store.latest_features("Karachi")["aqi"].tolist() == expected_values

    history = load_feature_dataset(path)
    assert get_latest_feature_row(history)["aqi"].tolist() == expected_values
