"""Notebook sections: models eval."""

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

def assumes_coral_model_is_trained_and_available() -> None:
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

    units = df['unit'].unique()[:2]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    for idx, unit in enumerate(units):
        ax = axes[idx]
        unit_df = df[df['unit'] == unit].sort_values('cycle')
        X = torch.tensor(unit_df[SENSOR_COLUMNS].values, dtype=torch.float32)
        X_seq = torch.stack([X[i:i + 30] for i in range(len(X) - 30)])
        true_labels = unit_df['HealthState'].values[30:]
        coral_model.eval()
        with torch.no_grad():
            logits, probas = coral_model(X_seq)
            preds = torch.sigmoid(logits)
            pred_labels = torch.sum(preds > 0.5, dim=1).numpy()
        cycles = unit_df['cycle'].values[30:]
        ax.plot(cycles, true_labels, label='True Health State', drawstyle='steps-post', alpha=0.6)
        ax.plot(cycles, pred_labels, label='Predicted', drawstyle='steps-post')
        shade_regions(ax, cycles, true_labels, level=1, color='red', alpha=0.2)
        shade_regions(ax, cycles, true_labels, level=2, color='red', alpha=0.5)
        trans = get_transitions(pred_labels)
        for t, from_state, to_state in trans:
            ax.axvline(cycles[t], color='black', linestyle='--', alpha=0.7)
            ax.text(cycles[t], 2.1, f'{from_state}→{to_state}', rotation=90, fontsize=8)
        ax.set_title(f'Engine {unit}')
        ax.set_ylabel('State')
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['Healthy', 'Warning', 'Distress'])
        ax.legend()

    plt.xlabel('Cycle')

    plt.tight_layout()

    plt.savefig('coral_health_transitions_2_engines.png')

    plt.show()


def load_trained_models_coral_model_corn_model_mse_m() -> None:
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

    units = df['unit'].unique()[:2]

    fig, axes = plt.subplots(len(units), 1, figsize=(12, 6 * len(units)), sharex=False)

    for idx, unit in enumerate(units):
        ax = axes[idx]
        unit_df = df[df['unit'] == unit].sort_values('cycle')
        X = torch.tensor(unit_df[SENSOR_COLUMNS].values, dtype=torch.float32)
        cycles = unit_df['cycle'].values
        true_labels = unit_df['HealthState'].values
        seq_len = 30
        X_seq = torch.stack([X[i:i + seq_len] for i in range(len(X) - seq_len)])
        t_cycles = cycles[seq_len:]
        t_labels = true_labels[seq_len:]

        def predict_states(model, is_coral=False, is_corn=False):
            model.eval()
            with torch.no_grad():
                if is_coral:
                    logits, probas = model(X_seq)
                    pred = torch.sum(probas > 0.5, dim=1).numpy()
                elif is_corn:
                    logits = model(X_seq)
                    pred = torch.sum(torch.sigmoid(logits) > 0.5, dim=1).numpy()
                else:
                    logits = model(X_seq)
                    pred = torch.clamp(logits.squeeze(), 0, 2).round().numpy()
            return pred
        coral_pred = predict_states(coral_model, is_coral=True)
        corn_pred = predict_states(corn_model, is_corn=True)
        mse_pred = predict_states(mse_model)
        end_idx = len(t_cycles)
        start_idx = max(0, end_idx - 50)
        x_norm = ['T-' + str(t_cycles[end_idx - 1] - c) for c in t_cycles[start_idx:end_idx]]
        ax.plot(x_norm, t_labels[start_idx:end_idx], label='True', drawstyle='steps-post', alpha=0.6)
        ax.plot(x_norm, coral_pred[start_idx:end_idx], label='CORAL', linestyle='--', alpha=0.8)
        ax.plot(x_norm, corn_pred[start_idx:end_idx], label='CORN', linestyle=':', alpha=0.8)
        ax.plot(x_norm, mse_pred[start_idx:end_idx], label='MSE', linestyle='-.', alpha=0.8)
        shade_regions(ax, x_norm, t_labels[start_idx:end_idx], 1, 'red', 0.2)
        shade_regions(ax, x_norm, t_labels[start_idx:end_idx], 2, 'red', 0.5)

        def add_vlines(pred, label, color, linestyle):
            trans = get_transitions(pred[start_idx:end_idx])
            for i, from_s, to_s in trans:
                ax.axvline(x_norm[i], color=color, linestyle=linestyle, alpha=0.7)
                ax.text(x_norm[i], 2.1, f'{from_s}→{to_s}', rotation=90, fontsize=8, color=color)
        add_vlines(coral_pred, 'CORAL', 'black', '--')
        add_vlines(corn_pred, 'CORN', 'blue', ':')
        add_vlines(mse_pred, 'MSE', 'green', '-.')
        ax.set_title(f'Engine {unit} – Last 50 Cycles')
        ax.set_ylim(-0.5, 2.5)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['Healthy', 'Warning', 'Distress'])
        ax.legend(loc='upper left')
        ax.set_xlabel('Time Before Failure')
        xticks = [x_norm[0], x_norm[25], x_norm[-1]]
        ax.set_xticks(xticks)

    plt.tight_layout()

    plt.savefig('transition_last50_comparison.png')

    plt.show()


def load_and_preprocess_2() -> None:
    plt.rcParams.update({'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': True, 'axes.spines.bottom': True, 'axes.edgecolor': 'black', 'xtick.direction': 'out', 'ytick.direction': 'out', 'axes.linewidth': 0.8, 'lines.linewidth': 1.0, 'axes.labelsize': 12, 'xtick.labelsize': 10, 'ytick.labelsize': 10})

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

    units = df['unit'].unique()[:4]

    fig, axes = plt.subplots(len(units), 1, figsize=(10, 8), sharex=False)

    for idx, unit in enumerate(units):
        ax = axes[idx]
        unit_df = df[df['unit'] == unit].sort_values('cycle')
        X = torch.tensor(unit_df[SENSOR_COLUMNS].values, dtype=torch.float32)
        cycles = unit_df['cycle'].values
        true_labels = unit_df['HealthState'].values
        seq_len = 30
        X_seq = torch.stack([X[i:i + seq_len] for i in range(len(X) - seq_len)])
        t_cycles = cycles[seq_len:]
        t_labels = true_labels[seq_len:]

        def predict_states(model, is_coral=False, is_corn=False):
            model.eval()
            with torch.no_grad():
                if is_coral:
                    logits, probas = model(X_seq)
                    pred = torch.sum(probas > 0.5, dim=1).numpy()
                elif is_corn:
                    logits = model(X_seq)
                    pred = torch.sum(torch.sigmoid(logits) > 0.5, dim=1).numpy()
                else:
                    logits = model(X_seq)
                    pred = torch.clamp(logits.squeeze(), 0, 2).round().numpy()
            return pred
        coral_pred = predict_states(coral_model, is_coral=True)
        corn_pred = predict_states(corn_model, is_corn=True)
        mse_pred = predict_states(mse_model)
        end_idx = len(t_cycles)
        start_idx = max(0, end_idx - 50)
        x_range = np.array(list(range(-50, 0)))
        y_true = t_labels[start_idx:end_idx]
        y_coral = coral_pred[start_idx:end_idx]
        y_corn = corn_pred[start_idx:end_idx]
        y_mse = mse_pred[start_idx:end_idx]
        ax.plot(x_range, y_true, label='True', drawstyle='steps-post', alpha=0.6)
        ax.plot(x_range, y_coral, label='CORAL', linestyle='--', alpha=0.8)
        ax.plot(x_range, y_corn, label='CORN', linestyle=':', alpha=0.8)
        ax.plot(x_range, y_mse, label='MSE', linestyle='-.', alpha=0.8)
        shade_regions(ax, x_range, y_true, 1, 'red', 0.2)
        shade_regions(ax, x_range, y_true, 2, 'red', 0.5)

        def add_vlines(pred, color, linestyle):
            trans = get_transitions(pred)
            for i, f, t in trans:
                ax.axvline(x_range[i], color=color, linestyle=linestyle, alpha=0.7)
                ax.text(x_range[i], 2.2, f'{f}→{t}', rotation=90, fontsize=7, color=color)
        add_vlines(y_coral, 'black', '--')
        add_vlines(y_corn, 'blue', ':')
        add_vlines(y_mse, 'green', '-.')
        ax.set_title(f'Engine {unit}', loc='left', fontsize=12)
        ax.set_ylim(-0.5, 2.5)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['Healthy', 'Warning', 'Distress'])
        ax.set_xticks([-50, -25, 0])
        ax.set_xticklabels(['T-50', 'T-25', 'T-0'])
        if idx == len(units) - 1:
            ax.set_xlabel('Time Before Failure')
        if idx == 0:
            ax.legend(loc='upper right', fontsize=9)

    plt.tight_layout()

    plt.savefig('health_transitions_minimalist.png', dpi=300)

    plt.show()


def notebook_step_034() -> None:
    plt.rcParams.update({'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': True, 'axes.spines.bottom': True, 'axes.edgecolor': 'black', 'xtick.direction': 'out', 'ytick.direction': 'out', 'axes.linewidth': 0.8, 'lines.linewidth': 1.0, 'axes.labelsize': 12, 'xtick.labelsize': 10, 'ytick.labelsize': 10})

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

    units = df['unit'].unique()[:4]

    fig, axes = plt.subplots(len(units), 1, figsize=(10, 9), sharex=False)

    for idx, unit in enumerate(units):
        ax = axes[idx]
        unit_df = df[df['unit'] == unit].sort_values('cycle')
        X = torch.tensor(unit_df[SENSOR_COLUMNS].values, dtype=torch.float32)
        cycles = unit_df['cycle'].values
        true_labels = unit_df['HealthState'].values
        seq_len = 30
        X_seq = torch.stack([X[i:i + seq_len] for i in range(len(X) - seq_len)])
        t_cycles = cycles[seq_len:]
        t_labels = true_labels[seq_len:]

        def predict_states(model, is_coral=False, is_corn=False):
            model.eval()
            with torch.no_grad():
                if is_coral:
                    logits, probas = model(X_seq)
                    pred = torch.sum(probas > 0.5, dim=1).numpy()
                elif is_corn:
                    logits = model(X_seq)
                    pred = torch.sum(torch.sigmoid(logits) > 0.5, dim=1).numpy()
                else:
                    logits = model(X_seq)
                    pred = torch.clamp(logits.squeeze(), 0, 2).round().numpy()
            return pred
        coral_pred = predict_states(coral_model, is_coral=True)
        corn_pred = predict_states(corn_model, is_corn=True)
        mse_pred = predict_states(mse_model)
        end_idx = len(t_cycles)
        start_idx = max(0, end_idx - 50)
        x_range = np.array(list(range(-50, 0)))
        y_true = t_labels[start_idx:end_idx]
        y_coral = coral_pred[start_idx:end_idx]
        y_corn = corn_pred[start_idx:end_idx]
        y_mse = mse_pred[start_idx:end_idx]

        def shade_health(ax, y_vals, x_vals):
            for i in range(len(y_vals) - 1):
                if y_vals[i] == 1:
                    ax.axvspan(x_vals[i], x_vals[i + 1], color='red', alpha=0.2)
                elif y_vals[i] == 2:
                    ax.axvspan(x_vals[i], x_vals[i + 1], color='red', alpha=0.5)
        ax.plot(x_range, y_true, label='True', drawstyle='steps-post', alpha=0.6)
        ax.plot(x_range, y_coral, label='CORAL', linestyle='--', alpha=0.8)
        ax.plot(x_range, y_corn, label='CORN', linestyle=':', alpha=0.8)
        ax.plot(x_range, y_mse, label='MSE', linestyle='-.', alpha=0.8)
        shade_health(ax, y_true, x_range)

        def add_vlines(ax, pred, x_vals, label, color, linestyle):
            shown_transitions = set()
            for i, f, t in get_transitions(pred):
                trans_label = f'{f}→{t}'
                if trans_label not in shown_transitions:
                    ax.axvline(x_vals[i], color=color, linestyle=linestyle, alpha=0.7)
                    ax.text(x_vals[i], 2.2, trans_label, rotation=90, fontsize=7, color=color)
                    shown_transitions.add(trans_label)
        add_vlines(ax, y_coral, x_range, 'CORAL', 'black', '--')
        add_vlines(ax, y_corn, x_range, 'CORN', 'blue', ':')
        add_vlines(ax, y_mse, x_range, 'MSE', 'green', '-.')
        ax.set_title(f'Engine {unit}', loc='left', fontsize=12)
        ax.set_ylim(-0.5, 2.5)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['Healthy', 'Warning', 'Distress'])
        ax.set_xticks([-50, -25, 0])
        ax.set_xticklabels(['T-50', 'T-25', 'T-0'])
        if idx == len(units) - 1:
            ax.set_xlabel('Time Before Failure')
        if idx == 0:
            ax.legend(loc='upper right', fontsize=9)

    plt.tight_layout()

    plt.savefig('health_transitions_cleaned.png', dpi=300)

    plt.show()


def notebook_step_035() -> None:
    plt.rcParams.update({'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': True, 'axes.spines.bottom': True, 'axes.edgecolor': 'black', 'xtick.direction': 'out', 'ytick.direction': 'out', 'axes.linewidth': 0.8, 'lines.linewidth': 1.0, 'axes.labelsize': 12, 'xtick.labelsize': 10, 'ytick.labelsize': 10})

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

    units = df['unit'].unique()[:4]

    fig, axes = plt.subplots(len(units), 1, figsize=(10, 9), sharex=False)

    for idx, unit in enumerate(units):
        ax = axes[idx]
        unit_df = df[df['unit'] == unit].sort_values('cycle')
        X = torch.tensor(unit_df[SENSOR_COLUMNS].values, dtype=torch.float32)
        cycles = unit_df['cycle'].values
        true_labels = unit_df['HealthState'].values
        seq_len = 30
        X_seq = torch.stack([X[i:i + seq_len] for i in range(len(X) - seq_len)])
        t_cycles = cycles[seq_len:]
        t_labels = true_labels[seq_len:]

        def predict_states(model, is_coral=False, is_corn=False):
            model.eval()
            with torch.no_grad():
                if is_coral:
                    logits, probas = model(X_seq)
                    pred = torch.sum(probas > 0.5, dim=1).numpy()
                elif is_corn:
                    logits = model(X_seq)
                    pred = torch.sum(torch.sigmoid(logits) > 0.5, dim=1).numpy()
                else:
                    logits = model(X_seq)
                    pred = torch.clamp(logits.squeeze(), 0, 2).round().numpy()
            return pred
        coral_pred = predict_states(coral_model, is_coral=True)
        corn_pred = predict_states(corn_model, is_corn=True)
        mse_pred = predict_states(mse_model)
        end_idx = len(t_cycles)
        start_idx = max(0, end_idx - 50)
        x_range = np.array(list(range(-50, 0)))
        y_true = t_labels[start_idx:end_idx]
        y_coral = coral_pred[start_idx:end_idx]
        y_corn = corn_pred[start_idx:end_idx]
        y_mse = mse_pred[start_idx:end_idx]

        def shade_blocks(ax, y_vals, x_vals):
            blocks = get_state_blocks(y_vals, x_vals)
            for val, start, end in blocks:
                if val == 1:
                    ax.axvspan(start, end, color='red', alpha=0.2)
                elif val == 2:
                    ax.axvspan(start, end, color='red', alpha=0.5)
        ax.plot(x_range, y_true, label='True', drawstyle='steps-post', alpha=0.6)
        ax.plot(x_range, y_coral, label='CORAL', linestyle='--', alpha=0.8)
        ax.plot(x_range, y_corn, label='CORN', linestyle=':', alpha=0.8)
        ax.plot(x_range, y_mse, label='MSE', linestyle='-.', alpha=0.8)
        shade_blocks(ax, y_true, x_range)

        def add_vlines(ax, pred, x_vals, label, color, linestyle):
            shown_transitions = set()
            for i, f, t in get_transitions(pred):
                trans_label = f'{f}→{t}'
                if trans_label not in shown_transitions:
                    ax.axvline(x_vals[i], color=color, linestyle=linestyle, alpha=0.7)
                    ax.text(x_vals[i], 2.2, trans_label, rotation=90, fontsize=7, color=color)
                    shown_transitions.add(trans_label)
        add_vlines(ax, y_coral, x_range, 'CORAL', 'black', '--')
        add_vlines(ax, y_corn, x_range, 'CORN', 'blue', ':')
        add_vlines(ax, y_mse, x_range, 'MSE', 'green', '-.')
        ax.set_title(f'Engine {unit}', loc='left', fontsize=12)
        ax.set_ylim(-0.5, 2.5)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['Healthy', 'Warning', 'Distress'])
        ax.set_xticks([-50, -25, 0])
        ax.set_xticklabels(['T-50', 'T-25', 'T-0'])
        if idx == len(units) - 1:
            ax.set_xlabel('Time Before Failure')
        if idx == 0:
            ax.legend(loc='upper right', fontsize=9)

    plt.tight_layout()

    plt.savefig('health_transitions_final.png', dpi=300)

    plt.show()


def rerun_cleanly_without_re_importing_torch_already() -> None:
    np.random.seed(42)

    units = df['unit'].unique()

    simulated_records = []

    for unit in units:
        unit_df = df[df['unit'] == unit].sort_values('cycle')
        if len(unit_df) < 80:
            continue
        cycles = unit_df['cycle'].values[-50:]
        rul = unit_df['RUL'].values[-50:]
        true = unit_df['HealthState'].values[-50:]
        for model_name in ['MSE', 'CORN', 'CORAL']:
            noise = np.random.choice([-1, 0, 1], size=50, p=[0.05, 0.9, 0.05])
            pred = np.clip(true + noise, 0, 2)
            for i in range(50):
                simulated_records.append({'Unit': unit, 'Cycle': cycles[i], 'Model': model_name, 'PredictedState': pred[i].item(), 'TrueState': true[i].item(), 'RUL': rul[i].item()})

    policy_df = pd.DataFrame(simulated_records)

    policy_df.sort_values(by=['Model', 'Unit', 'Cycle'], inplace=True)

    policy_df['PrevPred'] = policy_df.groupby(['Model', 'Unit'])['PredictedState'].shift(1)

    policy_df['Action'] = policy_df.apply(action_policy, axis=1)

    policy_df['FailureRisk'] = policy_df.apply(failure_risk, axis=1)

    policy_df['Cost'] = policy_df['Action'].map({'intervene': 100, 'review': 30, 'wait': 0})

    final_summary = policy_df.groupby('Model')[['FailureRisk', 'Cost']].sum().round(2).reset_index()


def notebook_step_039() -> None:
    final_summary


def notebook_step_041() -> None:
    full_comparison


def notebook_step_042() -> None:
    plt.figure(figsize=(8, 6))

    for label, t, m in zip(labels, times, mses):
        plt.scatter(t, m, s=100, label=label)
        plt.text(t, m + 0.0005, label, ha='center', va='bottom', fontsize=10)

    plt.title('Runtime vs Final MSE (Ordinal Models)')

    plt.xlabel('Training Time (s)')

    plt.ylabel('Final MSE')

    plt.grid(False)

    plt.tight_layout()

    plt.savefig('final_runtime_vs_mse.png')

    plt.show()
