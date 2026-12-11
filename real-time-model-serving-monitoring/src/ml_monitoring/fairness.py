"""Offline segment analysis for documented model-risk assessment."""

from __future__ import annotations

import numpy as np


def segment_performance_report(
    labels: np.ndarray,
    probabilities: np.ndarray,
    segments: np.ndarray,
    decision_threshold: float = 0.25,
    min_group_size: int = 30,
) -> list[dict[str, object]]:
    """Return transparent group metrics; this is not a compliance determination."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    group_values = np.asarray(segments).astype(str)
    if not (y.shape == p.shape == group_values.shape):
        raise ValueError("labels, probabilities and segments must have the same shape")
    results = []
    for group in sorted(np.unique(group_values)):
        mask = group_values == group
        if int(mask.sum()) < min_group_size:
            continue
        group_y = y[mask]
        group_p = p[mask]
        predicted_default = group_p >= decision_threshold
        actual_default = group_y == 1
        false_positive_rate = float(np.mean(predicted_default[~actual_default])) if np.any(~actual_default) else None
        false_negative_rate = float(np.mean(~predicted_default[actual_default])) if np.any(actual_default) else None
        observed_default_rate = float(group_y.mean())
        mean_probability = float(group_p.mean())
        results.append(
            {
                "segment": group,
                "applications": int(mask.sum()),
                "observed_default_rate": round(observed_default_rate, 6),
                "mean_predicted_default_probability": round(mean_probability, 6),
                "calibration_gap": round(abs(mean_probability - observed_default_rate), 6),
                "approval_rate": round(float(np.mean(~predicted_default)), 6),
                "false_positive_rate": round(false_positive_rate, 6) if false_positive_rate is not None else None,
                "false_negative_rate": round(false_negative_rate, 6) if false_negative_rate is not None else None,
            }
        )
    return results
