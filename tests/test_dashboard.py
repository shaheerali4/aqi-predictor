import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from src import config, explainability, feature_pipeline, model_registry, predict


DASHBOARD = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.mark.parametrize(
    ("history_case", "expected"),
    [("missing", []), ("mixed", [42.0]), ("legacy", [42.0, 95.0])],
)
def test_forecast_dashboard_uses_history_for_the_selected_location(
    tmp_path, monkeypatch, history_case, expected
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models" / "registry").mkdir(parents=True)

    streamlit = Mock()
    streamlit.sidebar.text_input.side_effect = lambda _label, value: value
    streamlit.sidebar.button.return_value = False
    streamlit.columns.return_value = [Mock(), Mock(), Mock()]
    monkeypatch.setitem(sys.modules, "streamlit", streamlit)

    monkeypatch.setattr(config, "load_config", lambda: SimpleNamespace(city="Karachi", country="Pakistan"))
    latest = pd.DataFrame({"aqi": [42.0]})
    monkeypatch.setattr(predict, "forecast_three_days", lambda **kwargs: (latest, latest))
    history = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4),
            "city": [" karachi ", "KARACHI", "Lahore", None],
            "country": [" PAKISTAN ", "Other country", "Pakistan", "Pakistan"],
            "aqi": [42.0, 95.0, 72.0, 36.0],
        }
    )
    if history_case == "missing":
        history = pd.DataFrame()
    elif history_case == "legacy":
        history = history.drop(columns="country")
    load_history = Mock(return_value=history)
    monkeypatch.setattr(feature_pipeline, "load_feature_dataset", load_history)

    registry = Mock()
    registry.best_record.return_value = {"model_name": "sample", "feature_columns": ["aqi"]}
    monkeypatch.setattr(model_registry, "LocalModelRegistry", lambda: registry)
    explain = Mock(return_value=pd.DataFrame({"feature": ["aqi"], "contribution": [0.0]}))
    monkeypatch.setattr(explainability, "explain_row", explain)

    runpy.run_path(str(DASHBOARD))

    streamlit.error.assert_not_called()
    load_history.assert_called_once_with()
    explain.assert_called_once()
    background = explain.call_args.kwargs["background"]
    if expected:
        assert background["aqi"].tolist() == expected
        streamlit.line_chart.assert_called_once()
        assert streamlit.line_chart.call_args.args[0].tolist() == expected
    else:
        assert background.empty
        streamlit.line_chart.assert_not_called()
        streamlit.info.assert_any_call("No historical data found yet. Run the backfill pipeline first.")
