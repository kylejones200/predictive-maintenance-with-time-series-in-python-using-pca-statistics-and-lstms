"""Models for the predictive maintenance RUL notebook."""

from __future__ import annotations

import torch
import torch.nn as nn
from coral_pytorch.layers import CoralLayer
from torchordinal.models import OrdinalLogisticModel

class CORALModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.backbone = LSTMBackbone()
        self.coral = CoralLayer(self.backbone.hidden_size, 3)

    def forward(self, x):
        logits = self.coral(self.backbone(x))
        return (logits, torch.sigmoid(logits))


class CORNModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.backbone = LSTMBackbone()
        self.out = nn.Linear(64, 2)

    def forward(self, x):
        return self.out(self.backbone(x))


class CornModel(nn.Module):

    def __init__(self, num_classes=3):
        super().__init__()
        self.backbone = LSTMBackbone()
        self.output = nn.Linear(self.backbone.hidden_size, num_classes - 1)

    def forward(self, x):
        return self.output(self.backbone(x))


class HealthLSTM(nn.Module):

    def __init__(self, input_size=21, hidden_size=64, output_size=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])


class HealthLSTMOrdinal(nn.Module):

    def __init__(self, input_size=21, hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])


class LSTMBackbone(nn.Module):

    def __init__(self, input_size=21, hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return h[-1]


class LSTMPredictor(nn.Module):

    def __init__(self, input_size=21, hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.output(h[-1])


class MSEModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.backbone = LSTMBackbone()
        self.out = nn.Linear(self.backbone.hidden_size, 1)

    def forward(self, x):
        return self.out(self.backbone(x))


class OrdinalLogitWrapper(nn.Module):

    def __init__(self, input_size=21, hidden_size=64, num_classes=3):
        super().__init__()
        self.backbone = LSTMBackbone(input_size, hidden_size)
        self.ordinal = OrdinalLogisticModel(hidden_size, num_classes)

    def forward(self, x):
        return self.ordinal(self.backbone(x))


class ScalarRegression(nn.Module):

    def __init__(self):
        super().__init__()
        self.backbone = LSTMBackbone()
        self.output = nn.Linear(self.backbone.hidden_size, 1)

    def forward(self, x):
        return self.output(self.backbone(x))
