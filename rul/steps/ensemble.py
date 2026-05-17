"""Notebook sections: ensemble."""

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

def load_and_preprocess_fd003_2() -> None:
    df = pd.read_csv('train_FD003.txt', sep='\\s+', header=None)

    cols = ['unit', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

    df.columns = cols

    rul = df.groupby('unit')['cycle'].max().reset_index()

    rul.columns = ['unit', 'max_cycle']

    df = df.merge(rul, on='unit')

    df['RUL'] = df['max_cycle'] - df['cycle']

    df['HealthState'] = pd.cut(df['RUL'], bins=[-1, 10, 30, np.inf], labels=[2, 1, 0]).astype(int)

    SENSOR_COLUMNS = [f'sensor_{i}' for i in range(1, 22)]

    scaler = MinMaxScaler()

    df[SENSOR_COLUMNS] = scaler.fit_transform(df[SENSOR_COLUMNS])

    dataset = TurbofanDataset(df)

    seq_data = torch.stack([x for x, _, _ in dataset])

    labels = torch.tensor([y for _, y, _ in dataset])

    features_df = pd.DataFrame([f for _, _, f in dataset])

    model = CORNModel()

    model.eval()

    with torch.no_grad():
        logits = model(seq_data)
        preds = corn_label_from_logits(logits).numpy()

    print('Prediction distribution (CORN):')

    print(Counter(preds))

    unique_preds = np.unique(preds)

    if len(unique_preds) < 2:
        print('Model predictions lack variation. Using true HealthState labels for SHAP.')
        y = labels.numpy()
    else:
        y = preds

    X = features_df

    train_data = lgb.Dataset(X, label=y)

    params = {'objective': 'regression_l1', 'verbosity': -1}

    lgb_model = lgb.train(params, train_data, num_boost_round=100)

    explainer = shap.TreeExplainer(lgb_model)

    shap_values = explainer.shap_values(X)

    shap.summary_plot(shap_values, X, show=False)

    plt.tight_layout()

    plt.savefig('shap_summary_corn_fd003_full.png')

    plt.show()


def load_and_preprocess_fd003_3() -> None:
    df = pd.read_csv('train_FD003.txt', sep='\\s+', header=None)

    cols = ['unit', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

    df.columns = cols

    rul = df.groupby('unit')['cycle'].max().reset_index()

    rul.columns = ['unit', 'max_cycle']

    df = df.merge(rul, on='unit')

    df['RUL'] = df['max_cycle'] - df['cycle']

    df['HealthState'] = pd.cut(df['RUL'], bins=[-1, 10, 30, np.inf], labels=[2, 1, 0]).astype(int)

    SENSOR_COLUMNS = [f'sensor_{i}' for i in range(1, 22)]

    scaler = MinMaxScaler()

    df[SENSOR_COLUMNS] = scaler.fit_transform(df[SENSOR_COLUMNS])

    dataset = TurbofanDataset(df)

    seq_data = torch.stack([x for x, _, _ in dataset])

    labels = torch.tensor([y for _, y, _ in dataset])

    features_df = pd.DataFrame([f for _, _, f in dataset])

    model = CORNModel()

    model.eval()

    with torch.no_grad():
        logits = model(seq_data)
        preds = corn_label_from_logits(logits).numpy()

    print('Prediction distribution (CORN):')

    print(Counter(preds))

    unique_preds = np.unique(preds)

    if len(unique_preds) < 2:
        print('Model predictions lack variation. Using true HealthState labels for SHAP.')
        y = labels.numpy()
    else:
        y = preds

    X = features_df

    train_data = lgb.Dataset(X, label=y)

    params = {'objective': 'regression_l1', 'verbosity': -1}

    lgb_model = lgb.train(params, train_data, num_boost_round=100)

    explainer = shap.TreeExplainer(lgb_model)

    shap_values = explainer.shap_values(X)

    shap.summary_plot(shap_values, X, show=False)

    plt.tight_layout()

    plt.savefig('shap_summary_with_force_fd003.png')

    plt.show()

    shap.initjs()

    force_plot = shap.force_plot(explainer.expected_value, shap_values[100], X.iloc[100], matplotlib=True, show=False)

    plt.tight_layout()

    plt.savefig('shap_force_plot_instance100.png')

    plt.show()


def load_fd003_dataset_3() -> None:
    cols = ['unit', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

    df = pd.read_csv('train_FD003.txt', sep='\\s+', header=None, names=cols)

    rul = df.groupby('unit')['cycle'].max().reset_index()

    rul.columns = ['unit', 'max_cycle']

    df = df.merge(rul, on='unit')

    df['RUL'] = df['max_cycle'] - df['cycle']

    df['HealthState'] = pd.cut(df['RUL'], bins=[-1, 10, 30, np.inf], labels=[2, 1, 0]).astype(int)

    SENSOR_COLUMNS = [f'sensor_{i}' for i in range(1, 22)]

    X = df[SENSOR_COLUMNS]

    y = df['HealthState']

    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

    model_logit = m.LogisticIT()

    model_logit.fit(X_train, y_train)

    y_pred_logit = model_logit.predict(X_test)

    train_data = lgb.Dataset(X_train, label=y_train)

    params = {'objective': 'regression_l1', 'verbosity': -1}

    model_gbm = lgb.train(params, train_data, num_boost_round=100)

    y_pred_gbm = model_gbm.predict(X_test).round().clip(0, 2).astype(int)

    y_pred_avg = ((y_pred_logit + y_pred_gbm) / 2).round().clip(0, 2).astype(int)

    ensemble_acc = accuracy_score(y_test, y_pred_avg)

    ensemble_mae = mean_absolute_error(y_test, y_pred_avg)

    residual = y_train - model_logit.predict(X_train)

    model_boost = lgb.LGBMRegressor()

    model_boost.fit(X_train, residual)

    y_pred_base = model_logit.predict(X_test)

    y_pred_resid = model_boost.predict(X_test)

    y_pred_combo = (y_pred_base + y_pred_resid).round().clip(0, 2).astype(int)

    boosted_acc = accuracy_score(y_test, y_pred_combo)

    boosted_mae = mean_absolute_error(y_test, y_pred_combo)

    {'Ensemble Accuracy': ensemble_acc, 'Ensemble MAE': ensemble_mae, 'Boosted Hybrid Accuracy': boosted_acc, 'Boosted Hybrid MAE': boosted_mae}


def full_ensemble_pipeline_for_ordered_health_state() -> None:
    cols = ['unit', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

    df = pd.read_csv('train_FD003.txt', sep='\\s+', header=None, names=cols)

    rul = df.groupby('unit')['cycle'].max().reset_index()

    rul.columns = ['unit', 'max_cycle']

    df = df.merge(rul, on='unit')

    df['RUL'] = df['max_cycle'] - df['cycle']

    df['HealthState'] = pd.cut(df['RUL'], bins=[-1, 10, 30, np.inf], labels=[2, 1, 0]).astype(int)

    SENSOR_COLUMNS = [f'sensor_{i}' for i in range(1, 22)]

    scaler = MinMaxScaler()

    df[SENSOR_COLUMNS] = scaler.fit_transform(df[SENSOR_COLUMNS])

    X = df[SENSOR_COLUMNS]

    y = df['HealthState']

    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

    train_data = lgb.Dataset(X_train, label=y_train)

    params = {'objective': 'regression_l1', 'verbosity': -1}

    model_gbm = lgb.train(params, train_data, num_boost_round=100)

    y_pred_gbm = model_gbm.predict(X_test).round().clip(0, 2).astype(int)

    corn_model = CORNModel()

    train(corn_model, corn_loss, lambda x: corn_label_from_logits(x).float())

    y_pred_lstm = get_lstm_preds(corn_model, df)

    min_len = min(len(y_pred_gbm), len(y_pred_lstm))

    y_pred_gbm = y_pred_gbm[:min_len]

    y_test = y_test.iloc[:min_len]

    y_pred_lstm = y_pred_lstm[:min_len]

    model_logit = model_gbm

    y_pred_logit = y_pred_gbm

    y_pred_avg = ((y_pred_logit + y_pred_gbm + y_pred_lstm) / 3).round().clip(0, 2).astype(int)

    acc_avg = accuracy_score(y_test, y_pred_avg)

    mae_avg = mean_absolute_error(y_test, y_pred_avg)

    X_stack = np.column_stack([y_pred_logit, y_pred_gbm, y_pred_lstm])

    meta_model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=500)

    meta_model.fit(X_stack, y_test[:len(X_stack)])

    y_pred_stack = meta_model.predict(X_stack)

    acc_stack = accuracy_score(y_test[:len(X_stack)], y_pred_stack)

    mae_stack = mean_absolute_error(y_test[:len(X_stack)], y_pred_stack)

    print(f'Averaging Ensemble - Accuracy: {acc_avg:.4f}, MAE: {mae_avg:.4f}')

    print(f'Stacked Ensemble - Accuracy: {acc_stack:.4f}, MAE: {mae_stack:.4f}')


def full_ensemble_pipeline_for_ordered_health_state_2() -> None:
    cols = ['unit', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

    df = pd.read_csv('train_FD003.txt', sep='\\s+', header=None, names=cols)

    rul = df.groupby('unit')['cycle'].max().reset_index()

    rul.columns = ['unit', 'max_cycle']

    df = df.merge(rul, on='unit')

    df['RUL'] = df['max_cycle'] - df['cycle']

    df['HealthState'] = pd.cut(df['RUL'], bins=[-1, 10, 30, np.inf], labels=[2, 1, 0]).astype(int)

    SENSOR_COLUMNS = [f'sensor_{i}' for i in range(1, 22)]

    scaler = MinMaxScaler()

    df[SENSOR_COLUMNS] = scaler.fit_transform(df[SENSOR_COLUMNS])

    X = df[SENSOR_COLUMNS]

    y = df['HealthState']

    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

    model_logit = m.LogisticIT()

    model_logit.fit(X_train, y_train)

    y_pred_logit = model_logit.predict(X_test)

    train_data = lgb.Dataset(X_train, label=y_train)

    params = {'objective': 'regression_l1', 'verbosity': -1}

    model_gbm = lgb.train(params, train_data, num_boost_round=100)

    y_pred_gbm = model_gbm.predict(X_test).round().clip(0, 2).astype(int)

    corn_model = CORNModel()

    train(corn_model, corn_loss, lambda x: corn_label_from_logits(x).float())

    y_pred_lstm = get_lstm_preds(corn_model, df)

    min_len = min(len(y_pred_logit), len(y_pred_gbm), len(y_pred_lstm))

    y_test = y_test.iloc[:min_len]

    y_pred_logit = y_pred_logit[:min_len]

    y_pred_gbm = y_pred_gbm[:min_len]

    y_pred_lstm = y_pred_lstm[:min_len]

    y_pred_avg = ((y_pred_logit + y_pred_gbm + y_pred_lstm) / 3).round().clip(0, 2).astype(int)

    acc_avg = accuracy_score(y_test, y_pred_avg)

    mae_avg = mean_absolute_error(y_test, y_pred_avg)

    X_stack = np.column_stack([y_pred_logit, y_pred_gbm, y_pred_lstm])

    meta_model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=500)

    meta_model.fit(X_stack, y_test)

    y_pred_stack = meta_model.predict(X_stack)

    acc_stack = accuracy_score(y_test, y_pred_stack)

    mae_stack = mean_absolute_error(y_test, y_pred_stack)

    print(f'Averaging Ensemble - Accuracy: {acc_avg:.4f}, MAE: {mae_avg:.4f}')

    print(f'Stacked Ensemble - Accuracy: {acc_stack:.4f}, MAE: {mae_stack:.4f}')


def load_and_preprocess_fd003_4() -> None:
    cols = ['unit', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

    df = pd.read_csv('train_FD003.txt', sep='\\s+', header=None, names=cols)

    rul = df.groupby('unit')['cycle'].max().reset_index()

    rul.columns = ['unit', 'max_cycle']

    df = df.merge(rul, on='unit')

    df['RUL'] = df['max_cycle'] - df['cycle']

    df['HealthState'] = pd.cut(df['RUL'], bins=[-1, 10, 30, np.inf], labels=[2, 1, 0]).astype(int)

    SENSOR_COLUMNS = [f'sensor_{i}' for i in range(1, 22)]

    scaler = MinMaxScaler()

    df[SENSOR_COLUMNS] = scaler.fit_transform(df[SENSOR_COLUMNS])

    dataset = TurbofanDataset(df)

    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    corn_model = CORNModel()

    train(corn_model, corn_loss, corn_label_from_logits)

    seq_len = 30

    df_seq = df.groupby('unit', group_keys=False).apply(lambda x: x.iloc[seq_len:]).reset_index(drop=True)

    X = df_seq[SENSOR_COLUMNS]

    y = df_seq['HealthState']

    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

    model_logit = m.LogisticIT()

    model_logit.fit(X_train, y_train)

    y_pred_logit = model_logit.predict(X_test)

    train_data = lgb.Dataset(X_train, label=y_train)

    params = {'objective': 'regression_l1', 'verbosity': -1}

    model_gbm = lgb.train(params, train_data, num_boost_round=100)

    y_pred_gbm = model_gbm.predict(X_test).round().clip(0, 2).astype(int)

    corn_input_df = df_seq.iloc[X_test.index].copy()

    corn_input_df['unit'] = df_seq.iloc[X_test.index]['unit'].values

    y_pred_lstm = get_corn_preds(corn_model, corn_input_df, seq_len=seq_len)

    min_len = min(len(y_test), len(y_pred_logit), len(y_pred_gbm), len(y_pred_lstm))

    y_test = y_test.iloc[:min_len]

    y_pred_logit = y_pred_logit[:min_len]

    y_pred_gbm = y_pred_gbm[:min_len]

    y_pred_lstm = y_pred_lstm[:min_len]

    y_pred_avg = ((y_pred_logit + y_pred_gbm + y_pred_lstm) / 3).round().clip(0, 2).astype(int)

    acc_avg = accuracy_score(y_test, y_pred_avg)

    mae_avg = mean_absolute_error(y_test, y_pred_avg)

    X_stack = np.column_stack([y_pred_logit, y_pred_gbm, y_pred_lstm])

    meta_model = LogisticRegression(solver='lbfgs', max_iter=500)

    meta_model.fit(X_stack, y_test)

    y_pred_stack = meta_model.predict(X_stack)

    acc_stack = accuracy_score(y_test, y_pred_stack)

    mae_stack = mean_absolute_error(y_test, y_pred_stack)

    print(f'\nAveraging Ensemble - Accuracy: {acc_avg:.4f}, MAE: {mae_avg:.4f}')

    print(f'Stacked Ensemble   - Accuracy: {acc_stack:.4f}, MAE: {mae_stack:.4f}')


def load_fd003_data() -> None:
    cols = ['unit', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

    df = pd.read_csv('train_FD003.txt', sep='\\s+', header=None, names=cols)

    SENSOR_COLUMNS = [f'sensor_{i}' for i in range(1, 22)]

    scaler = MinMaxScaler()

    df[SENSOR_COLUMNS] = scaler.fit_transform(df[SENSOR_COLUMNS])

    all_records = []

    for unit in df['unit'].unique():
        unit_df = df[df['unit'] == unit].sort_values('cycle')
        all_records.extend(extract_features(unit_df, window=30))

    feature_df = pd.DataFrame(all_records)

    labeled = []

    for unit in feature_df['unit'].unique():
        unit_df = feature_df[feature_df['unit'] == unit].copy()
        max_cycle = unit_df['cycle'].max()
        threshold = int(0.9 * max_cycle)
        unit_df['event'] = (unit_df['cycle'] >= threshold).astype(int)
        unit_df['time'] = max_cycle - unit_df['cycle']
        labeled.append(unit_df)

    df_labeled = pd.concat(labeled, ignore_index=True)

    model_df = df_labeled[['mean', 'std', 'skew', 'kurtosis', 'rms', 'time', 'event']]

    cph = CoxPHFitter()

    cph.fit(model_df, duration_col='time', event_col='event')

    cph.print_summary()

    kmf = KaplanMeierFitter()

    kmf.fit(durations=df_labeled['time'], event_observed=df_labeled['event'])

    plt.figure(figsize=(8, 6))

    kmf.plot_survival_function()

    plt.title('Survival Function for Turbofan Engine Distress')

    plt.xlabel('Cycles Before Distress')

    plt.ylabel('Survival Probability')

    plt.grid(True)

    plt.show()

    latest_sample = df_labeled[df_labeled['cycle'] == df_labeled['cycle'].max()]

    latest_features = latest_sample[['mean', 'std', 'skew', 'kurtosis', 'rms']].iloc[0]

    risk_score = predict_distress_risk(latest_features, cph)

    print('Distress risk score:', risk_score)


def load_fd003() -> None:
    cols = ['unit', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

    df = pd.read_csv('train_FD003.txt', sep='\\s+', header=None, names=cols)

    SENSOR_COLUMNS = [f'sensor_{i}' for i in range(1, 22)]

    scaler = MinMaxScaler()

    df[SENSOR_COLUMNS] = scaler.fit_transform(df[SENSOR_COLUMNS])

    feature_df = df.copy()

    features = feature_df.apply(extract_features, axis=1)

    feature_df = pd.concat([feature_df[['unit', 'cycle']], features], axis=1)

    labeled = []

    for unit in feature_df['unit'].unique():
        unit_df = feature_df[feature_df['unit'] == unit].copy()
        max_cycle = unit_df['cycle'].max()
        threshold = int(0.9 * max_cycle)
        unit_df['event'] = (unit_df['cycle'] >= threshold).astype(int)
        unit_df['time'] = max_cycle - unit_df['cycle']
        labeled.append(unit_df)

    df_labeled = pd.concat(labeled, ignore_index=True)

    model_df = df_labeled[['mean', 'std', 'skew', 'kurtosis', 'rms', 'time', 'event']]

    cph = CoxPHFitter()

    cph.fit(model_df, duration_col='time', event_col='event')

    cph.print_summary()

    kmf = KaplanMeierFitter()

    kmf.fit(durations=model_df['time'], event_observed=model_df['event'])

    plt.figure(figsize=(8, 6))

    kmf.plot_survival_function()

    plt.title('Survival Function for Turbofan Distress (FD003)')

    plt.xlabel('Cycles Before Distress')

    plt.ylabel('Survival Probability')

    plt.grid(True)

    plt.tight_layout()

    plt.show()

    latest_cycle = df_labeled[df_labeled['cycle'] == df_labeled['cycle'].max()]

    latest_features = latest_cycle[['mean', 'std', 'skew', 'kurtosis', 'rms']].iloc[0]

    risk_score = predict_distress_risk(latest_features, cph)

    print('Distress risk score:', risk_score)
