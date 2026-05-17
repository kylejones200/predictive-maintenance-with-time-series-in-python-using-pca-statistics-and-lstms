"""Inference for the predictive maintenance RUL notebook."""

from __future__ import annotations

import numpy as np
import torch
from coral_pytorch.dataset import corn_label_from_logits
from rul.cmapss import SENSOR_COLUMNS

def dataloader_to_numpy(loader):
    X_list, y_list = ([], [])
    for X_batch, y_batch in loader:
        X_list.append(X_batch.numpy())
        y_list.append(y_batch.numpy())
    X = np.vstack(X_list)
    y = np.concatenate(y_list).reshape(-1, 1)
    return (X, y)


def get_corn_preds(model, df, seq_len=30):
    model.eval()
    preds = []
    for unit in df['unit'].unique():
        unit_df = df[df['unit'] == unit].sort_values('cycle')
        sensor_data = unit_df[SENSOR_COLUMNS].values
        for i in range(len(sensor_data) - seq_len):
            x = torch.tensor(sensor_data[i:i + seq_len], dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits = model(x)
                pred = corn_label_from_logits(logits).item()
                preds.append(pred)
    return np.array(preds)


def get_lstm_preds(model, df, seq_len=30):
    model.eval()
    X_test_seq = []
    for unit in df['unit'].unique():
        unit_df = df[df['unit'] == unit].sort_values('cycle')
        X_vals = unit_df[SENSOR_COLUMNS].values
        for i in range(len(X_vals) - seq_len):
            X_test_seq.append(X_vals[i:i + seq_len])
    X_test_seq = torch.tensor(np.array(X_test_seq), dtype=torch.float32)
    with torch.no_grad():
        logits = model(X_test_seq)
        y_pred = corn_label_from_logits(logits).numpy().astype(int)
    return y_pred


def predict_distress_risk(row, model):
    return model.predict_partial_hazard(row.to_frame().T).values[0]
