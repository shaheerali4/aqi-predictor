import pandas as pd
import pytest

from src.data_processing import build_supervised_frame


def test_targets_use_calendar_days_and_do_not_cross_locations():
    frame = pd.DataFrame({
        "date": ["2026-01-01", "2026-01-01", "2026-01-03", "2026-01-02"],
        "city": ["A", "B", "A", "B"],
        "country": ["X"] * 4,
        "aqi": [10, 20, 30, 25],
    })
    result = build_supervised_frame(frame, horizons=(1, 2)).set_index(["city", "date"])
    a = result.loc[("A", pd.Timestamp("2026-01-01"))]
    b = result.loc[("B", pd.Timestamp("2026-01-01"))]
    assert pd.isna(a["target_aqi_tplus1"])
    assert a["target_aqi_tplus2"] == 30
    assert b["target_aqi_tplus1"] == 25
    assert pd.isna(b["target_aqi_tplus2"])


def test_duplicate_location_days_are_rejected():
    frame = pd.DataFrame({"date": ["2026-01-01"] * 2, "aqi": [10, 20]})
    with pytest.raises(ValueError, match="Duplicate dates"):
        build_supervised_frame(frame)
