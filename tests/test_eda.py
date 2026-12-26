import pandas as pd
import pytest

from src import eda, feature_pipeline
from src.eda import run_eda


def test_run_eda_writes_summary_and_charts(tmp_path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=10),
            "aqi": range(40, 50),
            "pm25": range(10, 20),
            "pm10": range(20, 30),
            "temperature": range(25, 35),
            "humidity": range(50, 60),
        }
    )
    summary = run_eda(frame, output_dir=tmp_path)

    assert int(summary.loc[summary["metric"] == "rows", "value"].iloc[0]) == 10
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "missingness.csv").exists()
    assert (tmp_path / "correlation.csv").exists()
    assert (tmp_path / "aqi_trend.png").exists()
    assert (tmp_path / "distributions.png").exists()
    assert (tmp_path / "correlation.png").exists()


def test_run_eda_guides_backfill_when_default_dataset_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(feature_pipeline, "PROCESSED_DIR", tmp_path)
    output_dir = tmp_path / "eda"

    with pytest.raises(RuntimeError, match="Run the backfill pipeline first"):
        run_eda(output_dir=output_dir)

    assert not output_dir.exists()


def test_run_eda_plots_string_dates_chronologically(tmp_path, monkeypatch):
    frame = pd.DataFrame({"date": ["2024-01-10", "2024-1-2", "2024-01-01"], "aqi": [60, 42, 45]})
    plotted_dates = []
    plot = eda.plt.plot

    def capture_plot(dates, readings, **kwargs):
        plotted_dates.extend(dates)
        return plot(dates, readings, **kwargs)

    monkeypatch.setattr(eda.plt, "plot", capture_plot)

    run_eda(frame, output_dir=tmp_path)

    assert plotted_dates == list(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-10"]))
