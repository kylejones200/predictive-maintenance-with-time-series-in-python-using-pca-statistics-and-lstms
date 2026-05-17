"""Notebook sections: intro."""

from __future__ import annotations

import inspect
import time

import lightgbm as lgb
import matplotlib.pyplot as plt
import mord as m
import numpy as np
import pandas as pd
import pandas_datareader.data as web
import seaborn as sns
import shap
import torch
import torch.nn as nn
import torchtuples as tt
import yfinance as yf
from collections import Counter, defaultdict
from coral_pytorch.dataset import corn_label_from_logits, levels_from_labelbatch, proba_to_label
from coral_pytorch.layers import CoralLayer
from coral_pytorch.losses import coral_loss, corn_loss
from corn import CornOrdinalCrossEntropyLoss
from fredapi import Fred
from hmmlearn import hmm
from hmmlearn.hmm import CategoricalHMM
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index
from pprint import pprint
from pycox.evaluation import EvalSurv
from pycox.models import CoxPH, LogisticHazard
from pycox.preprocessing.label_transforms import LabTransDiscreteTime
from scipy.stats import kurtosis, skew, wilcoxon
from sklearn.cluster import KMeans
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from skorch import NeuralNet
from skorch.dataset import Dataset as SkorchDataset
from spacecutter.callbacks import AscensionCallback
from spacecutter.losses import CumulativeLinkLoss
from spacecutter.models import OrdinalLogisticModel
from statsmodels.nonparametric.kernel_regression import KernelReg
from torch.utils.data import DataLoader, Dataset
from torchordinal.losses import OrdinalLogisticLoss
from torchordinal.models import OrdinalLogisticModel

from rul.cmapss import SENSOR_COLUMNS, load_fd003_train
from rul.datasets import TurbofanDataset, TurbofanOrdinalDataset
from rul.inference import dataloader_to_numpy, get_corn_preds, get_lstm_preds
from rul.labels import categorize_rul, extract_features
from rul.models import (
    CORALModel,
    CORNModel,
    CornModel,
    HealthLSTM,
    HealthLSTMOrdinal,
    LSTMBackbone,
    LSTMPredictor,
    MSEModel,
    OrdinalLogitWrapper,
    ScalarRegression,
)
from rul.policy import action_policy, decide, estimate_cost, expected_loss, failure_risk
from rul.training import train, train_model
from rul.transitions import get_state_blocks, get_transitions, shade_regions, transition_deltas

def notebook_step_001() -> None:
    url = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv'

    data = pd.read_csv(url, parse_dates=['Date'], index_col='Date')

    data.plot(figsize=(12, 6), legend=False, title='Daily Minimum Temperatures')

    plt.ylabel('Temperature (Celsius)')

    plt.show()

    data_reset = data.reset_index()

    data_reset['Time'] = np.arange(len(data_reset))

    kr = KernelReg(endog=data_reset['Temp'], exog=data_reset['Time'], var_type='c', bw='cv_ls')

    y_pred, _ = kr.fit(data_reset['Time'])

    plt.figure(figsize=(12, 6))

    plt.plot(data_reset['Date'], data_reset['Temp'], label='Original', alpha=0.4)

    plt.plot(data_reset['Date'], y_pred, label='Smoothed', color='red')

    plt.title('Kernel Regression on Temperature Data')

    plt.xlabel('Date')

    plt.ylabel('Temperature (Celsius)')

    plt.legend()

    plt.show()

    for lag in range(1, 8):
        data[f'lag_{lag}'] = data['Temp'].shift(lag)

    data.dropna(inplace=True)

    train = data[:'1988']

    test = data['1989':]

    X_train = train.drop('Temp', axis=1)

    y_train = train['Temp']

    X_test = test.drop('Temp', axis=1)

    y_test = test['Temp']

    knn = KNeighborsRegressor(n_neighbors=5)

    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)

    print(f'Mean Squared Error: {mse:.2f}')

    plt.figure(figsize=(12, 6))

    plt.plot(y_test.index, y_test, label='Actual')

    plt.plot(y_test.index, y_pred, label='Predicted')

    plt.title('k-NN Regression for Time Series Forecasting')

    plt.xlabel('Date')

    plt.ylabel('Temperature (Celsius)')

    plt.legend()

    plt.show()


def pip_install_mord_quiet_jupyter_only() -> None:
    np.random.seed(42)

    n = 200

    sentiment = np.zeros(n, dtype=int)

    for t in range(1, n):
        prob = [0.2, 0.5, 0.3] if sentiment[t - 1] == 1 else [0.3, 0.4, 0.3]
        sentiment[t] = np.random.choice([0, 1, 2], p=prob)

    dates = pd.date_range(start='2010-01-01', periods=n, freq='M')

    df = pd.DataFrame({'Date': dates, 'Sentiment': sentiment}).set_index('Date')

    df['Sentiment'].plot(figsize=(12, 6), drawstyle='steps-post')

    plt.title('Simulated Consumer Sentiment (Ordinal Time Series)')

    plt.ylabel('Sentiment Level (0 = Negative, 2 = Positive)')

    plt.show()

    df['lag1'] = df['Sentiment'].shift(1)

    df.dropna(inplace=True)

    X = df[['lag1']].astype(int)

    y = df['Sentiment']

    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

    model = m.LogisticIT()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print('Accuracy:', accuracy_score(y_test, y_pred))


def ar_1_latent_process() -> None:
    np.random.seed(0)

    n = 250

    latent = np.zeros(n)

    obs = np.zeros(n, dtype=int)

    for t in range(1, n):
        latent[t] = 0.7 * latent[t - 1] + np.random.normal()

    thresholds = [-np.inf, -0.5, 0.5, np.inf]

    for t in range(n):
        if latent[t] < thresholds[1]:
            obs[t] = 0
        elif latent[t] < thresholds[2]:
            obs[t] = 1
        else:
            obs[t] = 2

    df = pd.DataFrame({'Latent': latent, 'Observed': obs})

    fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax[0].plot(df['Latent'], color='gray')

    ax[0].set_title('Latent Process')

    ax[1].plot(df['Observed'], drawstyle='steps-post')

    ax[1].set_title('Observed Ordered Outcome')

    plt.tight_layout()

    plt.show()

    model = hmm.MultinomialHMM(n_components=3, n_iter=100)

    obs_reshaped = df['Observed'].values.reshape(-1, 1)

    model.fit(obs_reshaped)

    hidden_states = model.predict(obs_reshaped)

    plt.figure(figsize=(12, 6))

    plt.plot(df['Observed'].values, label='Observed', drawstyle='steps-post', alpha=0.6)

    plt.plot(hidden_states, label='Hidden State', drawstyle='steps-post')

    plt.title('Hidden Markov Model: Ordered Outcomes and Inferred States')

    plt.legend()

    plt.show()
