#!/usr/bin/env python3
"""Predictive maintenance: statistical RUL models and LSTM health-state classification."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml
from rul.evaluate import (
    CrossValConfig,
    cross_validate_health_lstm,
    load_prepared_cmapss,
)
from src.core import (
    calculate_rul,
    fit_exponential_regression,
    fit_weibull_aft,
    load_cmapss_data,
    plot_rul_predictions,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_config(config_path: Path | None = None) -> dict:
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def run_statistical(
    config: dict, data_path: Path, output_dir: Path, *, save_plots: bool
) -> None:
    df = load_cmapss_data(data_path, config["data"]["separator"])
    df = calculate_rul(df)
    sensor_cols = config["model"]["sensor_columns"]
    df_model = df[["unit_number", "time_in_cycles", "RUL"] + sensor_cols]
    if config["model"].get("exponential_regression", True):
        glm_results, X = fit_exponential_regression(df_model, sensor_cols)
        df_model = df_model.copy()
        df_model["predicted_rul_exp"] = glm_results.predict(X)
        logger.info("\n%s", glm_results.summary())
        plot_rul_predictions(
            df_model["RUL"],
            df_model["predicted_rul_exp"],
            "Exponential regression: actual vs predicted RUL",
            output_dir / "exp_regression_rul.png",
            plot=save_plots,
        )

    if config["model"].get("weibull_aft", True):
        aft = fit_weibull_aft(df_model, sensor_cols)
        logger.info("\n%s", aft.summary)


def run_lstm(config: dict, data_path: Path) -> None:
    lstm_cfg = config.get("lstm", {})
    df = load_prepared_cmapss(data_path, sep=config["data"]["separator"])
    cv = CrossValConfig(
        seq_len=lstm_cfg.get("seq_len", 30),
        n_splits=config.get("cv", {}).get("n_splits", 5),
        epochs=lstm_cfg.get("epochs", 20),
        batch_size=lstm_cfg.get("batch_size", 32),
        hidden_size=lstm_cfg.get("hidden_size", 64),
    )
    results = cross_validate_health_lstm(df, cv)
    summary = results[["accuracy", "cohen_kappa"]].mean()
    logger.info(
        "LSTM CV mean — accuracy: %.3f, cohen_kappa: %.3f",
        summary["accuracy"],
        summary["cohen_kappa"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predictive maintenance with PCA, statistics, and LSTMs"
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument(
        "--data-path", type=Path, default=None, help="CMAPSS train file"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="Directory for figures"
    )
    parser.add_argument(
        "--task",
        choices=("statistical", "lstm", "all"),
        default="all",
        help="Which analysis to run",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save diagnostic figures (statistical task)",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(config["output"]["figures_dir"])
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = Path(args.data_path or config["data"]["source"])
    if not data_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {data_path}\n"
            "Download NASA CMAPSS train_FD001.txt (or set --data-path)."
        )

    if args.task in ("statistical", "all"):
        run_statistical(config, data_path, output_dir, save_plots=args.plot)
    if args.task in ("lstm", "all"):
        run_lstm(config, data_path)

    logger.info("Done. Figures (if any) in %s", output_dir)


if __name__ == "__main__":
    main()
