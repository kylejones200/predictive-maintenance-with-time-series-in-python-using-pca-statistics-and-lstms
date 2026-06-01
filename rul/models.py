"""LSTM classifier for ordered health states."""

from __future__ import annotations

import torch
import torch.nn as nn


class HealthLSTM(nn.Module):
    """Sequence model: last LSTM hidden state -> 3-class health logits."""

    def __init__(
        self,
        n_sensors: int = 21,
        hidden_size: int = 64,
        n_classes: int = 3,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_sensors, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])
