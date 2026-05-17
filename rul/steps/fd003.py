"""Notebook sections: fd003."""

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

def load_fd003_dataset() -> None:
    cols = ['unit', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

    df = pd.read_csv('train_FD003.txt', sep='\\s+', header=None, names=cols)

    rul = df.groupby('unit')['cycle'].max().reset_index()

    rul.columns = ['unit', 'max_cycle']

    df = df.merge(rul, on='unit')

    df['RUL'] = df['max_cycle'] - df['cycle']

    df['HealthState'] = df['RUL'].apply(categorize_rul)

    unit_df = df[df['unit'] == 1].copy()

    X = unit_df['HealthState'].values.reshape(-1, 1)

    model = CategoricalHMM(n_components=3, n_iter=100, random_state=42)

    model.fit(X)

    unit_df['HiddenState'] = model.predict(X)

    plt.figure(figsize=(12, 6))

    plt.plot(unit_df['cycle'], unit_df['HealthState'], label='Observed Health State', drawstyle='steps-post', alpha=0.6)

    plt.plot(unit_df['cycle'], unit_df['HiddenState'], label='Inferred Hidden State', drawstyle='steps-post')

    plt.title('Engine 1: Observed Health State vs HMM Inferred Hidden State')

    plt.xlabel('Cycle')

    plt.ylabel('State')

    plt.yticks([0, 1, 2], ['Healthy', 'Warning', 'Distress'])

    plt.legend()

    plt.tight_layout()

    plt.savefig('engine1_hmm_states.png')

    plt.show()


def notebook_step_021() -> None:
    dataset = TurbofanDataset(df, seq_len=30)

    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = HealthLSTM(input_size=21, hidden_size=64, output_size=3)

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(20):
        total_loss = 0
        model.train()
        for X_batch, y_batch in loader:
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f'Epoch {epoch + 1}, Loss: {total_loss:.2f}')


def load_fd003_dataset_2() -> None:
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

    dataset = TurbofanDataset(df, seq_len=30)

    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = HealthLSTM()

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    loss_history = []

    for epoch in range(20):
        model.train()
        total_loss = 0
        for X_batch, y_batch in loader:
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        loss_history.append(total_loss)
        print(f'Epoch {epoch + 1}, Loss: {total_loss:.2f}')

    plt.figure(figsize=(10, 5))

    plt.plot(range(1, 21), loss_history, marker='o')

    plt.title('HealthLSTM: Training Loss per Epoch')

    plt.xlabel('Epoch')

    plt.ylabel('Loss')

    plt.grid(True)

    plt.tight_layout()

    plt.show()


def load_and_preprocess() -> None:
    cols = ['unit', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

    df = pd.read_csv('train_FD003.txt', sep='\\s+', header=None, names=cols)

    rul = df.groupby('unit')['cycle'].max().reset_index()

    rul.columns = ['unit', 'max_cycle']

    df = df.merge(rul, on='unit')

    df['RUL'] = df['max_cycle'] - df['cycle']

    df['HealthState'] = pd.cut(df['RUL'], bins=[-1, 10, 30, np.inf], labels=[2, 1, 0]).astype(float)

    SENSOR_COLUMNS = [f'sensor_{i}' for i in range(1, 22)]

    scaler = MinMaxScaler()

    df[SENSOR_COLUMNS] = scaler.fit_transform(df[SENSOR_COLUMNS])

    dataset = TurbofanOrdinalDataset(df)

    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = HealthLSTMOrdinal()

    loss_fn = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    loss_history = []

    for epoch in range(20):
        model.train()
        total_loss = 0
        for X_batch, y_batch in loader:
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        loss_history.append(total_loss)
        print(f'Epoch {epoch + 1}, Loss: {total_loss:.2f}')

    plt.figure(figsize=(10, 5))

    plt.plot(range(1, 21), loss_history, marker='o')

    plt.title('Ordinal HealthLSTM (Scalar Regression) - Training Loss')

    plt.xlabel('Epoch')

    plt.ylabel('MSE Loss')

    plt.grid(True)

    plt.tight_layout()

    plt.show()


def ordinal_health_state_prediction_fd003_benchmark() -> None:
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

    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    print('\\n== Scalar Regression ==')

    scalar_model = ScalarRegression()

    scalar_loss = nn.MSELoss()

    scalar_loss_trace, scalar_mse_trace = train_model(scalar_model, scalar_loss, transform_output=lambda x: x.squeeze())

    print('\\n== CORN Model ==')

    corn_model = CornModel()

    corn_loss = CornOrdinalCrossEntropyLoss()

    corn_loss_trace, corn_mse_trace = train_model(corn_model, corn_loss, transform_output=lambda x: x.sigmoid().sum(dim=1))

    print('\\n== Ordinal Logit Model ==')

    logit_model = OrdinalLogitWrapper()

    logit_loss = OrdinalLogisticLoss()

    logit_loss_trace, logit_mse_trace = train_model(logit_model, logit_loss, transform_output=lambda x: x.argmax(dim=1))

    plt.figure(figsize=(12, 5))

    plt.plot(scalar_mse_trace, label='Scalar (MSE)')

    plt.plot(corn_mse_trace, label='CORN')

    plt.plot(logit_mse_trace, label='Ordinal Logit')

    plt.title('MSE Comparison Across Ordinal Models')

    plt.xlabel('Epoch')

    plt.ylabel('Mean Squared Error')

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.show()


def load_and_preprocess_fd003() -> None:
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

    train_loader = DataLoader(dataset, batch_size=64, shuffle=True)

    print('\n--- Training Scalar MSE Model ---')

    mse_model = MSEModel()

    mse_loss = nn.MSELoss()

    mse_out = lambda x: x.squeeze()

    mse_loss_trace, mse_mse_trace = train(mse_model, mse_loss, mse_out)

    print('\n--- Training CORN Model ---')

    corn_model = CORNModel()

    corn_loss_trace, corn_mse_trace = train(corn_model, corn_loss, lambda x: corn_label_from_logits(x).float())

    print('\n--- Training CORAL Model ---')

    coral_model = CORALModel()

    coral_loss_trace, coral_mse_trace = train(coral_model, coral_loss, lambda x: proba_to_label(x).float())

    plt.figure(figsize=(12, 5))

    plt.plot(mse_mse_trace, label='MSE')

    plt.plot(corn_mse_trace, label='CORN')

    plt.plot(coral_mse_trace, label='CORAL')

    plt.xlabel('Epoch')

    plt.ylabel('MSE')

    plt.title('Ordinal Health Prediction: MSE Comparison')

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig('health_lstm_corn_coral_mse.png')

    plt.show()


def lstm_based_predictor() -> None:
    X_np, y_np = dataloader_to_numpy(train_loader)

    predictor = LSTMPredictor()

    model = OrdinalLogisticModel(predictor, num_classes=3)

    net = NeuralNet(module=OrdinalLogisticModel, module__predictor=predictor, module__num_classes=3, criterion=CumulativeLinkLoss, train_split=None, callbacks=[('ascension', AscensionCallback())], max_epochs=20, lr=0.001, batch_size=64, iterator_train__shuffle=True, verbose=1)

    start = time.time()

    net.fit(X_np, y_np)

    spacecutter_time = time.time() - start

    y_pred_proba = net.predict_proba(X_np)

    y_pred_labels = y_pred_proba.argmax(axis=1)

    spacecutter_mse = np.mean((y_pred_labels - y_np.flatten()) ** 2)

    mse_time = 40

    corn_time = 42

    coral_time = 44

    logit_time = 46

    labels = ['MSE', 'CORN', 'CORAL', 'Logit', 'Spacecutter']

    times = [mse_time, corn_time, coral_time, logit_time, spacecutter_time]

    mses = [mse_mse_trace[-1], corn_mse_trace[-1], coral_mse_trace[-1], logit_mse_trace[-1], spacecutter_mse]

    plt.figure(figsize=(8, 6))

    for label, t, m in zip(labels, times, mses):
        plt.scatter(t, m, s=100, label=label)
        plt.text(t + 0.5, m + 0.01, label)

    plt.title('Runtime vs Final MSE (All Ordinal Models)')

    plt.xlabel('Training Time (s)')

    plt.ylabel('Final MSE')

    plt.grid(True)

    plt.tight_layout()

    plt.savefig('runtime_vs_mse_with_spacecutter.png')

    plt.show()


def notebook_step_029() -> None:
    labels = ['MSE', 'CORN', 'CORAL', 'Spacecutter']

    times = [mse_time, corn_time, coral_time, spacecutter_time]

    mses = [mse_mse_trace[-1], corn_mse_trace[-1], coral_mse_trace[-1], spacecutter_mse]

    plt.figure(figsize=(8, 6))

    for label, t, m in zip(labels, times, mses):
        plt.scatter(t, m, s=100, label=label)
        plt.text(t + 0.5, m + 0.01, label)

    plt.title('Runtime vs Final MSE (Ordinal Models)')

    plt.xlabel('Training Time (s)')

    plt.ylabel('Final MSE')

    plt.grid(True)

    plt.tight_layout()

    plt.savefig('runtime_vs_mse_updated.png')

    plt.show()


def load_fd003_and_process() -> None:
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

    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    print('\\n--- Scalar MSE ---')

    mse_model = MSEModel()

    start = time.time()

    mse_loss, mse_mse = train(mse_model, nn.MSELoss(), lambda x: x.squeeze())

    mse_time = time.time() - start

    print('\\n--- CORN ---')

    corn_model = CORNModel()

    start = time.time()

    corn_loss_hist, corn_mse = train(corn_model, corn_loss, lambda x: corn_label_from_logits(x).float())

    corn_time = time.time() - start

    print('\\n--- CORAL ---')

    coral_model = CORALModel()

    start = time.time()

    coral_loss_hist, coral_mse = train(coral_model, coral_loss, lambda x: proba_to_label(x).float(), is_coral=True)

    coral_time = time.time() - start

    labels = ['MSE', 'CORN', 'CORAL']

    times = [mse_time, corn_time, coral_time]

    mses = [mse_mse[-1], corn_mse[-1], coral_mse[-1]]

    plt.figure(figsize=(8, 6))

    for label, t, m in zip(labels, times, mses):
        plt.scatter(t, m, s=100, label=label)
        plt.text(t + 0.5, m + 0.01, label)

    plt.title('Runtime vs Final MSE (Ordinal Models)')

    plt.xlabel('Training Time (s)')

    plt.ylabel('Final MSE')

    plt.grid(True)

    plt.tight_layout()

    plt.savefig('final_runtime_vs_mse.png')

    plt.show()
