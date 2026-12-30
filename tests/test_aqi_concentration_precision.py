import pytest

from src.utils import calculate_aqi


@pytest.mark.parametrize(
    ("pm25", "pm10", "expected"),
    [
        (12.05, None, 50.0),
        (35.49, None, 100.0),
        (35.59, None, 101.0),
        (None, 54.9, 50.0),
        (None, 154.9, 100.0),
        (None, 155.9, 101.0),
        (12.05, 155.9, 101.0),
        (-0.01, None, None),
        (float("nan"), float("inf"), None),
        (600.0, None, 500.0),
    ],
)
def test_concentrations_are_truncated_before_matching_breakpoints(pm25, pm10, expected):
    assert calculate_aqi(pm25=pm25, pm10=pm10) == expected
