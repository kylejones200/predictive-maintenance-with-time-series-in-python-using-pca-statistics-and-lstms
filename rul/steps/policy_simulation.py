"""Notebook sections: policy."""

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

def compute_average_transition_deltas_across_all_eng() -> None:
    engine_ids = df['unit'].unique()[:4]

    seq_len = 30

    delta_summary = defaultdict(list)

    for unit in engine_ids:
        unit_df = df[df['unit'] == unit].sort_values('cycle')
        X = torch.tensor(unit_df[SENSOR_COLUMNS].values, dtype=torch.float32)
        cycles = unit_df['cycle'].values
        true_labels = unit_df['HealthState'].values
        X_seq = torch.stack([X[i:i + seq_len] for i in range(len(X) - seq_len)])
        t_labels = true_labels[seq_len:]
        offset_range = np.array(list(range(-len(t_labels), 0)))

        def get_preds(model, coral=False, corn=False):
            model.eval()
            with torch.no_grad():
                if coral:
                    _, probas = model(X_seq)
                    return torch.sum(probas > 0.5, dim=1).numpy()
                elif corn:
                    logits = model(X_seq)
                    return torch.sum(torch.sigmoid(logits) > 0.5, dim=1).numpy()
                else:
                    logits = model(X_seq)
                    return torch.clamp(logits.squeeze(), 0, 2).round().numpy()
        coral_preds = get_preds(coral_model, coral=True)
        corn_preds = get_preds(corn_model, corn=False)
        mse_preds = get_preds(mse_model)
        for label, preds in zip(['CORAL', 'CORN', 'MSE'], [coral_preds, corn_preds, mse_preds]):
            deltas = transition_deltas(t_labels, preds, offset_range)
            for trans, delta_list in deltas.items():
                delta_summary[f'{label} {trans}'].extend(delta_list)

    average_deltas = {k: np.mean(v) for k, v in delta_summary.items()}

    average_deltas


def simulate_a_policy_evaluation_using_real_healthst() -> None:
    seq_len = 30

    simulated_records = []

    for unit in df['unit'].unique():
        unit_df = df[df['unit'] == unit].sort_values('cycle')
        X = torch.tensor(unit_df[SENSOR_COLUMNS].values, dtype=torch.float32)
        cycles = unit_df['cycle'].values
        rul = unit_df['RUL'].values
        true_states = unit_df['HealthState'].values
        if len(X) < seq_len + 50:
            continue
        X_seq = torch.stack([X[i:i + seq_len] for i in range(len(X) - seq_len)])
        last_X_seq = X_seq[-50:]
        last_cycles = cycles[seq_len:][-50:]
        last_rul = rul[seq_len:][-50:]
        last_true = true_states[seq_len:][-50:]

        def get_preds(model, coral=False, corn=False):
            model.eval()
            with torch.no_grad():
                if coral:
                    _, probas = model(last_X_seq)
                    return torch.sum(probas > 0.5, dim=1).numpy()
                elif corn:
                    logits = model(last_X_seq)
                    return torch.sum(torch.sigmoid(logits) > 0.5, dim=1).numpy()
                else:
                    logits = model(last_X_seq)
                    return torch.clamp(logits.squeeze(), 0, 2).round().numpy()
        coral_pred = get_preds(coral_model, coral=True)
        corn_pred = get_preds(corn_model, corn=False)
        mse_pred = get_preds(mse_model)
        for i in range(50):
            for model_name, pred in zip(['CORAL', 'CORN', 'MSE'], [coral_pred, corn_pred, mse_pred]):
                simulated_records.append({'Unit': unit, 'Cycle': last_cycles[i], 'Model': model_name, 'PredictedState': int(pred[i]), 'TrueState': int(last_true[i]), 'RUL': last_rul[i]})

    policy_df = pd.DataFrame(simulated_records)

    policy_df.sort_values(by=['Model', 'Unit', 'Cycle'], inplace=True)

    policy_df['PrevPred'] = policy_df.groupby(['Model', 'Unit'])['PredictedState'].shift(1)

    policy_df['Action'] = policy_df.apply(action_policy, axis=1)

    policy_df['FailureRisk'] = policy_df.apply(failure_risk, axis=1)

    policy_df['Cost'] = policy_df['Action'].map({'intervene': 100, 'review': 30, 'wait': 0})

    agg_risk = policy_df.groupby(['Model', 'Cycle'])['FailureRisk'].sum().reset_index()

    agg_cost = policy_df.groupby(['Model', 'Cycle'])['Cost'].sum().reset_index()

    agg = pd.merge(agg_risk, agg_cost, on=['Model', 'Cycle'])

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    for i, model in enumerate(['MSE', 'CORN', 'CORAL']):
        sub = agg[agg['Model'] == model]
        ax = axes[i]
        ax2 = ax.twinx()
        ax.plot(sub['Cycle'], sub['FailureRisk'], color='red', label='Failure Risk')
        ax2.plot(sub['Cycle'], sub['Cost'], color='blue', label='Cost')
        ax.set_ylabel('Risk', color='red')
        ax2.set_ylabel('Cost ($)', color='blue')
        ax.set_title(f'Policy Simulation – {model}')
        ax.grid(True, linestyle='--', alpha=0.3)

    plt.xlabel('Cycle')

    plt.tight_layout()

    plt.savefig('/mnt/data/engine_policy_simulation.png')

    plt.show()


def compute_a_no_action_baseline_where_all_predictio() -> None:
    baseline_df = policy_df.copy()

    baseline_df['Action'] = 'wait'

    baseline_df['FailureRisk'] = baseline_df['PredictedState'].map({0: 0.01, 1: 0.1, 2: 0.3})

    baseline_df['Cost'] = 0

    baseline_summary = baseline_df.groupby('Model')[['FailureRisk', 'Cost']].sum().round(2).reset_index()

    baseline_summary['Model'] = 'No Action'

    full_comparison = pd.concat([final_summary, baseline_summary], ignore_index=True)


def simulate_health_states_0_healthy_1_warning_2_dis() -> None:
    np.random.seed(42)

    n = 200

    true = [1]

    for _ in range(n - 1):
        last = true[-1]
        move = np.random.choice([-1, 0, 1], p=[0.1, 0.8, 0.1])
        true.append(max(0, min(2, last + move)))

    model_a = [max(0, x - np.random.choice([0, 1], p=[0.8, 0.2])) for x in true]

    model_b = [min(2, x + np.random.choice([0, 1], p=[0.8, 0.2])) for x in true]

    df = pd.DataFrame({'True': true, 'Model_A': model_a, 'Model_B': model_b})

    kappa_a = cohen_kappa_score(df['True'], df['Model_A'], weights='quadratic')

    kappa_b = cohen_kappa_score(df['True'], df['Model_B'], weights='quadratic')

    print(f"Weighted Cohen's Kappa (Model A): {kappa_a:.2f}")

    print(f"Weighted Cohen's Kappa (Model B): {kappa_b:.2f}")

    df['Error_A'] = (df['True'] - df['Model_A']).abs()

    df['Error_B'] = (df['True'] - df['Model_B']).abs()

    stat, p = wilcoxon(df['Error_A'], df['Error_B'])

    print(f'Wilcoxon test p-value: {p:.4f}')

    calib = pd.DataFrame({'True': df['True'].value_counts(normalize=True).sort_index(), 'Model_A': df['Model_A'].value_counts(normalize=True).sort_index(), 'Model_B': df['Model_B'].value_counts(normalize=True).sort_index()})

    print('\nCalibration Summary:')

    print(calib)

    cm_a = confusion_matrix(df['True'], df['Model_A'])

    cm_b = confusion_matrix(df['True'], df['Model_B'])

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    sns.heatmap(cm_a, annot=True, fmt='d', ax=ax[0], cmap='Blues', xticklabels=[0, 1, 2], yticklabels=[0, 1, 2])

    ax[0].set_title('Confusion Matrix - Model A')

    ax[0].set_xlabel('Predicted')

    ax[0].set_ylabel('Actual')

    sns.heatmap(cm_b, annot=True, fmt='d', ax=ax[1], cmap='Blues', xticklabels=[0, 1, 2], yticklabels=[0, 1, 2])

    ax[1].set_title('Confusion Matrix - Model B')

    ax[1].set_xlabel('Predicted')

    ax[1].set_ylabel('Actual')

    plt.tight_layout()

    plt.savefig('confusion_matrices.png')

    plt.show()

    df['Policy_A'] = df['Model_A'].apply(decide)

    df['Policy_B'] = df['Model_B'].apply(decide)

    for model in ['A', 'B']:
        df[f'Cost_{model}'] = df[f'Policy_{model}'].apply(estimate_cost)
        df[f'ExpectedLoss_{model}'] = df.apply(lambda row: expected_loss(row['True'], row[f'Policy_{model}']), axis=1)
        df[f'Total_{model}'] = df[f'Cost_{model}'] + df[f'ExpectedLoss_{model}']

    summary = df[['Total_A', 'Total_B']].mean().to_frame(name='Average Total Cost')

    print('\nPolicy Impact Summary:')

    print(summary)
