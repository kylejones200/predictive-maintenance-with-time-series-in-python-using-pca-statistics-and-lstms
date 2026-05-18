"""PyTorch datasets for engine sensor sequences."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class HealthSequenceDataset(Dataset):
    """Windowed sensor sequences with integer health-state labels."""

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]
