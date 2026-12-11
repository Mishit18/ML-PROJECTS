"""Offline, explicitly assumed decision-cost analysis for calibrated scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostAssumptions:
    loss_given_default: float = 0.45
    opportunity_cost_rate: float = 0.02


def policy_frontier(
    probability_default: np.ndarray,
    exposure: np.ndarray,
    assumptions: CostAssumptions = CostAssumptions(),
    thresholds: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """Score possible approval cutoffs using transparent modeled costs.

    This is a policy-analysis aid; the assumed LGD and opportunity-cost rate are
    not observed profit or institutional policy.
    """
    probability = np.asarray(probability_default, dtype=float)
    amount = np.asarray(exposure, dtype=float)
    if probability.shape != amount.shape or probability.size == 0:
        raise ValueError("probability_default and exposure must be non-empty arrays of the same shape")
    cuts = thresholds if thresholds is not None else np.quantile(probability, np.linspace(0.05, 0.95, 19))
    rows = []
    for threshold in np.unique(cuts):
        approved = probability <= threshold
        expected_default_loss = float(np.sum(probability[approved] * amount[approved] * assumptions.loss_given_default))
        expected_decline_opportunity_cost = float(
            np.sum((1.0 - probability[~approved]) * amount[~approved] * assumptions.opportunity_cost_rate)
        )
        rows.append(
            {
                "pd_threshold": round(float(threshold), 6),
                "approval_rate": round(float(approved.mean()), 6),
                "expected_default_loss": round(expected_default_loss, 6),
                "expected_decline_opportunity_cost": round(expected_decline_opportunity_cost, 6),
                "modeled_total_decision_cost": round(expected_default_loss + expected_decline_opportunity_cost, 6),
            }
        )
    return rows


def select_min_cost_threshold(frontier: list[dict[str, float]]) -> dict[str, float]:
    if not frontier:
        raise ValueError("frontier must not be empty")
    return min(frontier, key=lambda row: row["modeled_total_decision_cost"])
