"""Tests for the rul package (no CMAPSS files required)."""

import numpy as np
import pandas as pd
from rul.data import (
    add_health_state,
    add_rul,
    build_sequences,
    rul_to_health_state,
    unit_time_series_splits,
)
from rul.evaluate import classification_metrics


def _synthetic_cmapss(n_units: int = 4, cycles: int = 40) -> pd.DataFrame:
    rows = []
    for unit in range(1, n_units + 1):
        for t in range(1, cycles + 1):
            row = {"unit_number": unit, "time_in_cycles": t}
            row.update({f"op_setting_{i}": 0.0 for i in range(1, 4)})
            row.update({f"sensor_measurement_{i}": float(t + i) for i in range(1, 22)})
            rows.append(row)
    return pd.DataFrame(rows)


def test_rul_and_health_labels():
    df = add_health_state(add_rul(_synthetic_cmapss()))
    assert (df["RUL"] > 0).all()
    assert set(df["HealthState"]) <= {0, 1, 2}
    assert rul_to_health_state(50) == 0
    assert rul_to_health_state(20) == 1
    assert rul_to_health_state(5) == 2


def test_sequences_and_unit_splits():
    df = add_health_state(add_rul(_synthetic_cmapss()))
    X, y, units = build_sequences(df, seq_len=10)
    assert X.shape[1] == 10
    assert X.shape[2] == 21
    assert len(y) == len(units)
    folds = unit_time_series_splits(units, n_splits=2)
    assert len(folds) == 2
    for train_idx, test_idx in folds:
        assert len(set(train_idx) & set(test_idx)) == 0


def test_classification_metrics():
    y_true = np.array([0, 1, 2, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0])
    m = classification_metrics(y_true, y_pred)
    assert 0 <= m["accuracy"] <= 1
    assert "cohen_kappa" in m
