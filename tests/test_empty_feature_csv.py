import pandas as pd
import pytest

from src.feature_pipeline import load_feature_dataset
from src.feature_store import LocalFeatureStore


@pytest.mark.parametrize("contents", ["", "\n\n"])
def test_empty_csv_is_treated_as_missing_feature_data(tmp_path, contents):
    path = tmp_path / "features.csv"
    path.write_text(contents, encoding="utf-8")
    store = LocalFeatureStore(path)

    assert load_feature_dataset(path).empty
    assert store.read_features().empty

    fresh = pd.DataFrame({"date": ["2024-01-01"], "city": ["Karachi"], "aqi": [42]})
    store.write_features(fresh)
    assert store.latest_features("Karachi")["aqi"].tolist() == [42]
