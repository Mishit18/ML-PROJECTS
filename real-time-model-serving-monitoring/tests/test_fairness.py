import numpy as np

from src.ml_monitoring.fairness import segment_performance_report


def test_segment_report_returns_calibration_and_error_rates():
    result = segment_performance_report(
        np.array([0, 1, 0, 1, 0, 1]),
        np.array([0.1, 0.8, 0.2, 0.7, 0.3, 0.6]),
        np.array(["a", "a", "a", "b", "b", "b"]),
        min_group_size=3,
    )
    assert len(result) == 2
    assert set(result[0]) >= {"calibration_gap", "false_positive_rate", "false_negative_rate"}
    assert result[0]["applications"] == 3
