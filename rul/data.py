"""CMAPSS loading, RUL labels, and leakage-safe sequence construction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler

CMAPSS_COLUMNS = (
    ["unit_number", "time_in_cycles"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_measurement_{i}" for i in range(1, 22)]
)
SENSOR_COLUMNS = [f"sensor_measurement_{i}" for i in range(1, 22)]


def load_cmapss(path: Path | str, sep: str = r"\s+") -> pd.DataFrame:
    """Load a CMAPSS training file (space-separated, no header)."""
    return pd.read_csv(
        path, sep=sep, header=None, names=CMAPSS_COLUMNS, engine="python"
    )


def add_rul(df: pd.DataFrame, *, min_rul: float = 1e-3) -> pd.DataFrame:
    """Add per-row remaining useful life from the last cycle per engine."""
    out = df.copy()
    out["max_cycle"] = out.groupby("unit_number")["time_in_cycles"].transform("max")
    out["RUL"] = out["max_cycle"] - out["time_in_cycles"]
    out["RUL"] = out["RUL"].clip(lower=min_rul)
    return out


def rul_to_health_state(
    rul: float, *, healthy_above: int = 30, warning_above: int = 10
) -> int:
    """Map RUL to 0=healthy, 1=warning, 2=distress."""
    if rul > healthy_above:
        return 0
    if rul > warning_above:
        return 1
    return 2


def add_health_state(
    df: pd.DataFrame,
    *,
    healthy_above: int = 30,
    warning_above: int = 10,
) -> pd.DataFrame:
    out = df.copy()
    out["HealthState"] = out["RUL"].apply(
        rul_to_health_state,
        healthy_above=healthy_above,
        warning_above=warning_above,
    )
    return out


def scale_sensors(
    df: pd.DataFrame, scaler: MinMaxScaler | None = None
) -> tuple[pd.DataFrame, MinMaxScaler]:
    """Min-max scale sensor columns; fit scaler when none is passed."""
    out = df.copy()
    fitted = scaler or MinMaxScaler()
    if scaler is None:
        out[SENSOR_COLUMNS] = fitted.fit_transform(out[SENSOR_COLUMNS])
    else:
        out[SENSOR_COLUMNS] = fitted.transform(out[SENSOR_COLUMNS])
    return out, fitted


def build_sequences(
    df: pd.DataFrame,
    *,
    seq_len: int = 30,
    label_col: str = "HealthState",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build (n_samples, seq_len, n_sensors) windows and labels.
    Returns X, y, and unit_number for each sample (for unit-based CV).
    """
    xs, ys, units = [], [], []
    for unit_id, group in df.groupby("unit_number"):
        group = group.sort_values("time_in_cycles")
        sensors = group[SENSOR_COLUMNS].to_numpy(dtype=np.float32)
        labels = group[label_col].to_numpy()
        for i in range(len(sensors) - seq_len):
            xs.append(sensors[i : i + seq_len])
            ys.append(labels[i + seq_len])
            units.append(unit_id)
    if not xs:
        raise ValueError("No sequences produced; check seq_len and dataframe length.")
    return np.stack(xs), np.asarray(ys, dtype=np.int64), np.asarray(units)


def unit_time_series_splits(
    unit_ids: np.ndarray, n_splits: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Forward-chaining CV: assign whole engines to train or test per fold."""
    unique_units = np.array(sorted(pd.unique(unit_ids)))
    tscv = TimeSeriesSplit(n_splits=n_splits)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for train_units, test_units in tscv.split(unique_units):
        train_set = set(unique_units[train_units])
        test_set = set(unique_units[test_units])
        train_idx = np.where(np.isin(unit_ids, list(train_set)))[0]
        test_idx = np.where(np.isin(unit_ids, list(test_set)))[0]
        folds.append((train_idx, test_idx))
    return folds
