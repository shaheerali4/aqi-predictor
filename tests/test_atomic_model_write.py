import joblib
import pytest

from src import model_registry


def test_failed_model_write_preserves_existing_artifact(tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"previous")

    def fail(model, temporary):
        from pathlib import Path
        Path(temporary).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(model_registry.joblib, "dump", fail)
    with pytest.raises(OSError, match="disk full"):
        model_registry._dump_model_atomic("model", path)
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def test_successful_model_write_can_be_loaded(tmp_path):
    path = tmp_path / "model.joblib"
    model_registry._dump_model_atomic({"value": 42}, path)
    assert joblib.load(path) == {"value": 42}
