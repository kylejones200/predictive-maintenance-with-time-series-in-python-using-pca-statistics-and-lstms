# Predictive Maintenance with PCA, Statistics, and LSTMs

This project demonstrates predictive maintenance using PCA, statistical models, and LSTM neural networks.

## Article

Medium article: [Predictive Maintenance with Time Series in Python Using PCA, Statistics, and LSTMs](https://medium.com/@kylejones_47003/predictive-maintenance-with-time-series-in-python-using-pca-statistics-and-lstms-430aa8e79fc5)

## Project Structure

```
.
├── README.md                    # This file
├── main.py                      # CLI entry point
├── predictive_maintenance_RUL.py  # Same as main.py (legacy name)
├── config.yaml                  # Data paths and model settings
├── src/core.py                  # Poisson GLM and Weibull AFT on RUL
├── rul/                         # LSTM health-state pipeline
│   ├── data.py                  # CMAPSS load, RUL, sequences, unit CV splits
│   ├── models.py                # HealthLSTM
│   ├── train.py                 # Training loop
│   └── evaluate.py              # Metrics and cross-validation
├── survival/                    # Separate survival-analysis package
├── tests/                       # Unit tests (no data files required)
└── images/                      # Output figures
```

## Run

Place `train_FD001.txt` (NASA CMAPSS) in the project root, or pass `--data-path`.

```bash
# Statistical RUL models + LSTM health-state CV (default)
python main.py

# Only Poisson GLM / Weibull AFT
python main.py --task statistical --plot

# Only LSTM cross-validation
python main.py --task lstm
```

## Configuration

Edit `config.yaml` to customize:
- Data source and separator
- Sensor columns for modeling
- Model selection (exponential regression, Weibull AFT)
- Output settings

## Methods

### Exponential Regression
- Poisson GLM with log link
- Models RUL as exponential function of sensors
- Fast and interpretable

### Weibull AFT Model
- Accelerated Failure Time model
- Handles censored data
- Provides survival probabilities

## Caveats

- Requires CMAPSS dataset or similar format.
- RUL values must be positive (zero values are replaced with small epsilon).
- Model performance depends on sensor selection.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).
