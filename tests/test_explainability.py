from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import explainability


def test_explainer_predicts_with_the_fitted_pipeline(monkeypatch):
    background = pd.DataFrame({"temperature": [20.0, 25.0, 30.0], "pm25": [3.0, 6.0, 9.0]})
    model = Pipeline(
        [("imputer", SimpleImputer()), ("scaler", StandardScaler()), ("model", Ridge())]
    )
    model.fit(background, [40.0, 70.0, 120.0])
    row = pd.DataFrame({"pm25": [np.nan], "temperature": [28.0]})
    expected = model.predict(row[background.columns])
    predictions = []

    def explainer(predict, values):
        np.testing.assert_array_equal(values, background.to_numpy())

        def explain(masked_rows):
            predictions.extend(predict(masked_rows))
            return SimpleNamespace(values=np.array([[1.0, -3.0]]))

        return explain

    monkeypatch.setattr(explainability, "shap", SimpleNamespace(Explainer=explainer))
    result = explainability.explain_row(model, row, background.columns.tolist(), background)

    np.testing.assert_allclose(predictions, expected)
    assert result["feature"].tolist() == ["pm25", "temperature"]
    assert result["contribution"].tolist() == [-3.0, 1.0]


def test_explanation_is_empty_when_shap_is_unavailable(monkeypatch):
    monkeypatch.setattr(explainability, "shap", None)

    result = explainability.explain_row(None, pd.DataFrame({"aqi": [42]}), ["aqi"])

    assert result.empty
    assert result.columns.tolist() == ["feature", "contribution"]


def test_explanation_is_empty_when_model_features_are_missing(monkeypatch):
    monkeypatch.setattr(explainability, "shap", SimpleNamespace())

    result = explainability.explain_row(None, pd.DataFrame({"aqi": [42]}), ["pm25"])

    assert result.empty
