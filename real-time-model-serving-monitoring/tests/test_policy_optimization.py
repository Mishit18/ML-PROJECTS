import numpy as np

from src.ml_monitoring.policy_optimization import policy_frontier, select_min_cost_threshold


def test_policy_frontier_reports_transparent_modeled_costs():
    frontier = policy_frontier(
        np.array([0.01, 0.05, 0.30, 0.80]),
        np.array([100.0, 100.0, 100.0, 100.0]),
        thresholds=np.array([0.05, 0.30]),
    )
    assert len(frontier) == 2
    assert frontier[0]["approval_rate"] == 0.5
    assert frontier[0]["modeled_total_decision_cost"] > 0
    assert select_min_cost_threshold(frontier) in frontier
