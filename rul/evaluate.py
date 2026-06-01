"""Metrics and unit-based cross-validation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from torch.utils.data import DataLoader

from rul.data import (
    SENSOR_COLUMNS,
    add_health_state,
    add_rul,
    build_sequences,
    load_cmapss,
    scale_sensors,
    unit_time_series_splits,
)
from rul.datasets import HealthSequenceDataset
from rul.models import HealthLSTM
from rul.train import TrainConfig, fit_classifier, predict_classes

logger = logging.getLogger(__name__)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    labels = [0, 1, 2]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


@dataclass
class CrossValConfig:
    seq_len: int = 30
    n_splits: int = 5
    epochs: int = 20
    batch_size: int = 32
    hidden_size: int = 64
    device: str = "cpu"


def cross_validate_health_lstm(
    df: pd.DataFrame, config: CrossValConfig | None = None
) -> pd.DataFrame:
    """
    Leakage-safe CV: scaler and model are fit only on training engines each fold.
    """
    cfg = config or CrossValConfig()
    X, y, units = build_sequences(df, seq_len=cfg.seq_len)
    folds = unit_time_series_splits(units, n_splits=cfg.n_splits)
    rows: list[dict] = []
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        train_units = set(units[train_idx])
        test_units = set(units[test_idx])
        df_train = df[df["unit_number"].isin(train_units)]
        df_test = df[df["unit_number"].isin(test_units)]
        df_train_s, scaler = scale_sensors(df_train)
        df_test_s, _ = scale_sensors(df_test, scaler)
        X_tr, y_tr, _ = build_sequences(df_train_s, seq_len=cfg.seq_len)
        X_te, y_te, _ = build_sequences(df_test_s, seq_len=cfg.seq_len)
        train_loader = DataLoader(
            HealthSequenceDataset(X_tr, y_tr),
            batch_size=cfg.batch_size,
            shuffle=True,
        )
        test_loader = DataLoader(
            HealthSequenceDataset(X_te, y_te),
            batch_size=cfg.batch_size,
            shuffle=False,
        )
        model = HealthLSTM(n_sensors=len(SENSOR_COLUMNS), hidden_size=cfg.hidden_size)
        fit_classifier(
            model,
            train_loader,
            config=TrainConfig(
                epochs=cfg.epochs,
                batch_size=cfg.batch_size,
                device=cfg.device,
            ),
            val_loader=test_loader,
        )
        y_pred = predict_classes(model, test_loader, device=cfg.device)
        metrics = classification_metrics(y_te, y_pred)
        rows.append(
            {
                "fold": fold_idx,
                **{k: v for k, v in metrics.items() if k != "confusion_matrix"},
            }
        )
        logger.info(
            "Fold %d: accuracy=%.3f kappa=%.3f",
            fold_idx,
            metrics["accuracy"],
            metrics["cohen_kappa"],
        )

    return pd.DataFrame(rows)


def main() -> None:
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from rul.data import CMAPSS_COLUMNS, add_health_state, add_rul

    np.random.seed(42)
    rows = []
    for unit in range(1, 6):
        for cycle in range(1, 41):
            rows.append([unit, cycle, 0.0, 0.0, 0.0, *np.random.randn(21).tolist()])
    df = pd.DataFrame(rows, columns=CMAPSS_COLUMNS)
    df = add_health_state(add_rul(df))
    cfg = CrossValConfig(seq_len=10, n_splits=2, epochs=2, batch_size=16)
    results = cross_validate_health_lstm(df, cfg)
    summary = results[["accuracy", "cohen_kappa"]].mean()
    logger.info(
        "Synthetic CMAPSS CV — accuracy: %.3f, cohen_kappa: %.3f",
        summary["accuracy"],
        summary["cohen_kappa"],
    )


if __name__ == "__main__":
    main()


def load_prepared_cmapss(path: str | Path, *, sep: str = r"\s+") -> pd.DataFrame:
    """Load CMAPSS data with RUL and health-state labels (sensors not scaled)."""
    df = load_cmapss(path, sep=sep)
    df = add_rul(df)
    return add_health_state(df)
