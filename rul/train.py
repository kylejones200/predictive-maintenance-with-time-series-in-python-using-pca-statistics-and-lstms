"""Training and inference helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 32
    lr: float = 1e-3
    device: str = "cpu"


def fit_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    *,
    config: TrainConfig | None = None,
    val_loader: DataLoader | None = None,
) -> list[float]:
    """Train a classifier; return per-epoch training loss."""
    cfg = config or TrainConfig()
    device = torch.device(cfg.device)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()
    history: list[float] = []
    for _epoch in range(cfg.epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        history.append(epoch_loss / max(n_batches, 1))
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            n_val = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    val_loss += loss_fn(model(xb), yb).item()
                    n_val += 1
            # val loss available for extensions; not logged to keep output quiet

    return history


def predict_classes(
    model: nn.Module, loader: DataLoader, *, device: str = "cpu"
) -> np.ndarray:
    """Return predicted class indices for every sample in the loader."""
    model.eval()
    dev = torch.device(device)
    model = model.to(dev)
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for xb, _yb in loader:
            logits = model(xb.to(dev))
            preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)
