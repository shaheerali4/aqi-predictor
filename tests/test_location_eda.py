import pandas as pd

from src import eda


def test_trend_keeps_locations_separate(tmp_path, monkeypatch):
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-01", "2026-01-02"] * 2),
        "city": ["A", "A", "B", "B"],
        "country": ["X"] * 4,
        "aqi": [10, 12, 80, 82],
    })
    calls = []
    plot = eda.plt.plot

    def capture(dates, values, **kwargs):
        calls.append((list(values), kwargs.get("label")))
        return plot(dates, values, **kwargs)

    monkeypatch.setattr(eda.plt, "plot", capture)
    eda.run_eda(frame, output_dir=tmp_path)
    assert calls == [([10, 12], "A / X"), ([80, 82], "B / X")]
    assert (tmp_path / "aqi_trend.png").exists()
