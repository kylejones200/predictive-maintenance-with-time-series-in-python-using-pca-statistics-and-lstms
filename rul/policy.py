"""Policy for the predictive maintenance RUL notebook."""

from __future__ import annotations

def action_policy(row):
    if row['PredictedState'] == 2:
        return 'intervene'
    elif row['PrevPred'] == 0 and row['PredictedState'] == 1:
        return 'review'
    else:
        return 'wait'


def decide(action):
    if action == 2:
        return 'intervene'
    elif action == 1:
        return 'review'
    return 'none'


def estimate_cost(policy):
    if policy == 'intervene':
        return 20
    elif policy == 'review':
        return 5
    return 0


def expected_loss(true_class, policy):
    base_risk = [10, 50, 100][true_class]
    if policy == 'intervene':
        return base_risk * 0.4
    elif policy == 'review':
        return base_risk * 0.7
    return base_risk


def failure_risk(row):
    base_risk = [0.01, 0.1, 0.3][int(row['PredictedState'])]
    if row['Action'] == 'intervene':
        return base_risk * 0.5
    elif row['Action'] == 'review':
        return base_risk * 0.75
    else:
        return base_risk
