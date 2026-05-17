"""Datasets for the predictive maintenance RUL notebook."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset
from rul.cmapss import SENSOR_COLUMNS

class TurbofanDataset(Dataset):

    def __init__(self, df, seq_len=30):
        self.X, self.y = ([], [])
        for unit in df['unit'].unique():
            unit_df = df[df['unit'] == unit].sort_values('cycle')
            sensor_data = unit_df[SENSOR_COLUMNS].values
            labels = unit_df['HealthState'].values
            for i in range(len(sensor_data) - seq_len):
                self.X.append(sensor_data[i:i + seq_len])
                self.y.append(labels[i + seq_len])
        self.X = torch.tensor(self.X, dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (self.X[idx], self.y[idx])


class TurbofanOrdinalDataset(Dataset):

    def __init__(self, df, seq_len=30):
        self.seq_len = seq_len
        X, y = ([], [])
        for unit in df['unit'].unique():
            unit_df = df[df['unit'] == unit].sort_values('cycle')
            sensors = unit_df[SENSOR_COLUMNS].values
            labels = unit_df['HealthState'].values
            for i in range(len(sensors) - seq_len):
                X.append(sensors[i:i + seq_len])
                y.append(labels[i + seq_len])
        self.X = torch.from_numpy(np.array(X)).float()
        self.y = torch.from_numpy(np.array(y)).float().unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (self.X[idx], self.y[idx])
