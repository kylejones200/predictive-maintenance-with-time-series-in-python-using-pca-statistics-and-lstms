"""CMAPSS FD003 constants and shared loading helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

CMAPSS_COLUMNS = (
    ["unit", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]


def load_fd003_train(
    path: str = "train_FD003.txt",
    *,
    scale_sensors: bool = True,
) -> tuple[pd.DataFrame, MinMaxScaler | None]:
    """Load NASA CMAPSS FD003 training data with RUL and health states."""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=CMAPSS_COLUMNS)
    rul = df.groupby("unit")["cycle"].max().reset_index()
    rul.columns = ["unit", "max_cycle"]
    df = df.merge(rul, on="unit")
    df["RUL"] = df["max_cycle"] - df["cycle"]
    from rul.labels import categorize_rul

    df["HealthState"] = df["RUL"].apply(categorize_rul)
    scaler = None
    if scale_sensors:
        scaler = MinMaxScaler()
        df[SENSOR_COLUMNS] = scaler.fit_transform(df[SENSOR_COLUMNS])
    return df, scaler
