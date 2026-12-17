import pytest

from llmopt.runtime.timing import measure_operation


def test_builtin_calibration_and_measurements():
    result = measure_operation(lambda: sum(range(100)), {
        "min_time_seconds": 0.001, "max_loops": 1000000, "warmups": 1, "values_per_process": 3,
    })
    assert result["engine"] == "builtin"
    assert result["seconds"] > 0
    assert len(result["values"]) == 3
    assert len(result["warmups"]) == 1
    assert result["calibration"][-1]["seconds"] >= 0.001


def test_calibration_limit_fails_closed():
    with pytest.raises(RuntimeError, match="max_loops"):
        measure_operation(lambda: None, {
            "min_time_seconds": 5, "max_loops": 1, "warmups": 1, "values_per_process": 3,
        })
