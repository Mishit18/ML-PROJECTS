"""LightGBM TreeSHAP-style local contribution summaries for model debugging."""

from __future__ import annotations

import numpy as np
import pandas as pd


def local_model_signals(
    model: object,
    feature_names: list[str],
    features: list[float],
    top_k: int = 3,
) -> list[dict[str, object]]:
    """Return strongest non-bias LightGBM contribution signals for one prediction.

    Contributions are to raw model score before probability calibration. They are
    diagnostic explanation signals, not legally sufficient adverse-action reasons.
    """
    booster = getattr(model, "booster_", None)
    if booster is None:
        return []
    frame = pd.DataFrame([np.asarray(features, dtype=float)], columns=feature_names)
    contributions = np.asarray(booster.predict(frame, pred_contrib=True), dtype=float)[0][:-1]
    indices = np.argsort(np.abs(contributions))[::-1][:top_k]
    return [
        {
            "feature": feature_names[int(idx)],
            "contribution": round(float(contributions[int(idx)]), 6),
            "direction": (
                "increases_raw_default_risk"
                if contributions[int(idx)] > 0
                else "decreases_raw_default_risk"
            ),
        }
        for idx in indices
    ]
