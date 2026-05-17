"""Training for the predictive maintenance RUL notebook."""

from __future__ import annotations

import torch

def train(model, loss_fn, output_fn, loader, epochs=10):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for X_batch, y_batch in loader:
            logits = model(X_batch)
            loss = loss_fn(logits, y_batch, 3)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f'Epoch {epoch + 1:2d}: Loss = {total_loss:.4f}')


def train_model(model, loss_fn, loader, transform_output=None, epochs=20):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_trace, mse_trace = ([], [])
    model.train()
    for epoch in range(epochs):
        total_loss, total_mse, count = (0, 0, 0)
        for X_batch, y_batch in loader:
            y_pred = model(X_batch)
            if transform_output:
                pred_scalar = transform_output(y_pred)
            else:
                pred_scalar = y_pred.squeeze()
            optimizer.zero_grad()
            loss = loss_fn(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_mse += ((pred_scalar.round().clamp(0, 2) - y_batch.float()) ** 2).sum().item()
            count += len(y_batch)
        loss_trace.append(total_loss)
        mse_trace.append(total_mse / count)
        print(f'Epoch {epoch + 1:2d}: Loss = {total_loss:.2f}, MSE = {mse_trace[-1]:.4f}')
    return (loss_trace, mse_trace)
