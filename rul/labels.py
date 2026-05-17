"""Labels for the predictive maintenance RUL notebook."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from rul.cmapss import SENSOR_COLUMNS

def categorize_rul(rul):
    if rul > 30:
        return 0
    elif rul > 10:
        return 1
    else:
        return 2


def extract_features(row):
    values = row[SENSOR_COLUMNS].values
    return pd.Series({'mean': values.mean(), 'std': values.std(), 'skew': skew(values), 'kurtosis': kurtosis(values), 'rms': np.sqrt(np.mean(values ** 2))})
