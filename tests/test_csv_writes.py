import pandas as pd
import pytest

from src.utils import write_csv_atomically


def test_csv_failure_preserves_the_previous_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "observations.csv"
    original = "date,aqi\n2024-01-01,42\n"
    path.write_text(original, encoding="utf-8")
    frame = pd.DataFrame({"date": ["2024-01-02"], "aqi": [48]})

    def fail_mid_write(handle, *, index):
        handle.write("partial CSV")
        raise OSError("disk full")

    monkeypatch.setattr(frame, "to_csv", fail_mid_write)

    with pytest.raises(OSError, match="disk full"):
        write_csv_atomically(frame, path)

    assert path.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [path]


def test_csv_success_replaces_the_snapshot(tmp_path):
    path = tmp_path / "observations.csv"
    path.write_text("old\n", encoding="utf-8")
    frame = pd.DataFrame({"date": ["2024-01-02"], "aqi": [48]})

    write_csv_atomically(frame, path)

    pd.testing.assert_frame_equal(pd.read_csv(path), frame)
    assert list(tmp_path.iterdir()) == [path]
