"""Notebook sections: macro."""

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

def download_from_fred_via_pandas_datareader_or_use() -> None:
    df = web.DataReader('NFIBETEX', 'fred', start='2000-01-01')

    df.dropna(inplace=True)

    df['Ordinal'] = df['NFIBETEX'].astype(int) + 1

    X = df['Ordinal'].values.reshape(-1, 1)

    model = hmm.MultinomialHMM(n_components=3, n_iter=100, random_state=42)

    model.fit(X)

    hidden_states = model.predict(X)

    df['Hidden_State'] = hidden_states

    plt.figure(figsize=(12, 6))

    plt.plot(df.index, df['Ordinal'], label='Observed Outlook (Ordinal)', drawstyle='steps-post', alpha=0.6)

    plt.plot(df.index, df['Hidden_State'], label='Inferred Hidden State', drawstyle='steps-post')

    plt.title('NFIB: Good Time to Expand Business (Ordinal) with Hidden Markov States')

    plt.xlabel('Date')

    plt.yticks([0, 1, 2], ['Negative', 'Neutral', 'Positive'])

    plt.legend()

    plt.tight_layout()

    plt.savefig('nfib_hmm_hidden_states.png')

    plt.show()


def replace_this_with_your_actual_fred_api_key() -> None:
    fred = Fred(api_key='8f058d10ec8c788296c040ea09e634d5')

    series = fred.get_series('NFIBETEX', observation_start='2000-01-01')

    df = series.to_frame(name='NFIBETEX')

    df.index.name = 'Date'

    df.dropna(inplace=True)

    df['Ordinal'] = df['NFIBETEX'].astype(int) + 1


def download_consumer_sentiment_index_from_fred() -> None:
    df = web.DataReader('UMCSENT', 'fred', start='2000-01-01')

    df = df.dropna().rename(columns={'UMCSENT': 'Sentiment'})

    df['Ordinal'] = pd.cut(df['Sentiment'], bins=[-np.inf, 70, 85, np.inf], labels=[0, 1, 2]).astype(int)


def notebook_step_009() -> None:
    model = hmm.MultinomialHMM(n_components=3, n_iter=100, random_state=42)

    X = df['Ordinal'].values.reshape(-1, 1)

    model.fit(X)

    df['Hidden_State'] = model.predict(X)


def notebook_step_010() -> None:
    plt.figure(figsize=(12, 6))

    plt.plot(df.index, df['Ordinal'], drawstyle='steps-post', label='Observed Sentiment (Ordinal)', alpha=0.6)

    plt.plot(df.index, df['Hidden_State'], drawstyle='steps-post', label='Hidden State')

    plt.title('Consumer Sentiment (Ordinal) and Inferred HMM States')

    plt.xlabel('Date')

    plt.ylabel('State')

    plt.legend()

    plt.tight_layout()

    plt.savefig('umcsent_hmm_hidden_states.png')

    plt.show()


def step_1_load_and_clean_the_data() -> None:
    df = web.DataReader('UMCSENT', 'fred', start='2000-01-01')

    df = df.dropna().rename(columns={'UMCSENT': 'Sentiment'})

    quantiles = df['Sentiment'].quantile([0.33, 0.66])

    df['Ordinal'] = pd.cut(df['Sentiment'], bins=[-np.inf, quantiles[0.33], quantiles[0.66], np.inf], labels=[0, 1, 2]).astype(int)

    X = df['Ordinal'].values.reshape(-1, 1)

    model = hmm.MultinomialHMM(n_components=3, n_iter=100, random_state=42)

    model.n_features = 3

    model.fit(X)

    df['Hidden_State'] = model.predict(X)

    plt.figure(figsize=(12, 6))

    plt.plot(df.index, df['Ordinal'], drawstyle='steps-post', label='Observed Sentiment (Ordinal)', alpha=0.6)

    plt.plot(df.index, df['Hidden_State'], drawstyle='steps-post', label='Hidden State')

    plt.title('Consumer Sentiment (Ordinal, Quantile-Binned) and HMM Inferred States')

    plt.xlabel('Date')

    plt.ylabel('State')

    plt.legend()

    plt.tight_layout()

    plt.savefig('umcsent_fixed_hmm_states.png')

    plt.show()


def step_1_load_data() -> None:
    model = CategoricalHMM(n_components=3, n_iter=100, random_state=42)

    model.fit(X)

    df['Hidden_State'] = model.predict(X)

    df = web.DataReader('UMCSENT', 'fred', start='2000-01-01')

    df = df.dropna().rename(columns={'UMCSENT': 'Sentiment'})

    df['Ordinal'] = pd.qcut(df['Sentiment'], q=3, labels=False)

    X = df['Ordinal'].values.reshape(-1, 1)

    model = CategoricalHMM(n_components=3, n_iter=100, random_state=42)

    model.fit(X)

    df['Hidden_State'] = model.predict(X)

    plt.figure(figsize=(12, 6))

    plt.plot(df.index, df['Ordinal'], drawstyle='steps-post', label='Observed Ordinal Sentiment', alpha=0.6)

    plt.plot(df.index, df['Hidden_State'], drawstyle='steps-post', label='Inferred Hidden State')

    plt.title('University of Michigan Sentiment (Ordinal) and Inferred HMM States')

    plt.xlabel('Date')

    plt.ylabel('State')

    plt.legend()

    plt.tight_layout()

    plt.savefig('umcsent_hmm_categorical.png')

    plt.show()


def notebook_step_013() -> None:
    print(df['Ordinal'].value_counts())


def notebook_step_014() -> None:
    df['Ordinal'].groupby(df['Ordinal']).apply(lambda x: (x.index.min(), x.index.max()))

    df['Hidden_State'].value_counts()

    fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    df['Sentiment'].plot(ax=ax[0], title='Raw Sentiment')

    df['Ordinal'].plot(ax=ax[1], title='Ordinal Category (0=Low, 2=High)', drawstyle='steps-post')

    df['Hidden_State'].plot(ax=ax[2], title='Inferred Hidden State', drawstyle='steps-post')

    plt.tight_layout()

    plt.savefig('umcsent_diagnostics.png')

    plt.show()


def notebook_step_015() -> None:
    df['Hidden_State'].value_counts()


def notebook_step_016() -> None:
    model = CategoricalHMM(n_components=2, n_iter=100, random_state=42)

    df['Delta'] = df['Sentiment'].diff().fillna(0)

    df['Delta_Ordinal'] = pd.qcut(df['Delta'], q=3, labels=False)

    for i, probs in enumerate(model.emissionprob_):
        print(f'State {i}: {[round(p, 3) for p in probs]}')


def notebook_step_017() -> None:
    symbols = np.array([[0], [1], [2]])

    log_likelihoods = model._compute_log_likelihood(symbols)

    probs = np.exp(log_likelihoods)

    for i, row in enumerate(probs.T):
        print(f'State {i}: {[round(p, 3) for p in row]}')


def this_works_for_categoricalhmm_from_hmmlearn_0_3() -> None:
    model.emissionprob_

    emissions = model._compute_log_likelihood(np.array([[0], [1], [2]]))

    print('Log-likelihoods of each observation per state:')

    pprint(emissions)


def notebook_step_019() -> None:
    df.head()
