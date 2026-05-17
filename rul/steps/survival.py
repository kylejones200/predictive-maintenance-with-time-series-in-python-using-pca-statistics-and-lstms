"""Notebook sections: survival."""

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

def use_previously_created_df_labeled() -> None:
    import matplotlib.pyplot as plt
    from lifelines import KaplanMeierFitter

    # Use previously created df_labeled (from FD003, no rolling)
    df_labeled["rms_group"] = pd.qcut(df_labeled["rms"], q=2, labels=["low", "high"])

    kmf = KaplanMeierFitter()
    plt.figure(figsize=(10, 6))

    for group in ["low", "high"]:
        mask = df_labeled["rms_group"] == group
        kmf.fit(
            df_labeled[mask]["time"],
            event_observed=df_labeled[mask]["event"],
            label=f"RMS: {group}",
        )
        kmf.plot_survival_function(ci_show=False)

    plt.title("Kaplan-Meier Survival Curves by RMS Group (FD003)")
    plt.xlabel("Cycles Before Distress")
    plt.ylabel("Survival Probability")
    plt.grid(True)
    plt.tight_layout()
    plt.legend()
    plt.show()

    from lifelines.utils import concordance_index

    # Predict partial hazard (risk score)
    df_labeled["risk_score"] = cph.predict_partial_hazard(df_labeled)

    # Higher risk should correspond to shorter time
    c_index = concordance_index(
        df_labeled["time"], -df_labeled["risk_score"], df_labeled["event"]
    )
    print(f"Concordance Index: {c_index:.3f}")


def group_by_rms_or_any_other_feature() -> None:
    df_labeled['rms_group'] = pd.qcut(df_labeled['rms'], q=2, labels=['low', 'high'])

    kmf = KaplanMeierFitter()

    plt.figure(figsize=(10, 6))

    for group in ['low', 'high']:
        mask = df_labeled['rms_group'] == group
        kmf.fit(df_labeled[mask]['time'], event_observed=df_labeled[mask]['event'], label=f'RMS: {group}')
        kmf.plot_survival_function(ci_show=False)

    plt.title('Kaplan-Meier Survival Curves by RMS Group (Time to Failure)')

    plt.xlabel('Cycles Until Failure')

    plt.ylabel('Survival Probability')

    plt.grid(True)

    plt.tight_layout()

    plt.legend()

    plt.show()


def notebook_step_055() -> None:
    df_labeled['risk_score'] = cph.predict_partial_hazard(df_labeled)

    c_index = concordance_index(df_labeled['time'], -df_labeled['risk_score'], df_labeled['event'])

    print(f'Concordance Index (Failure): {c_index:.3f}')


def load_and_preprocess_fd003_5() -> None:
    cols = ['unit', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

    df = pd.read_csv('train_FD003.txt', sep='\\s+', header=None, names=cols)

    op_cols = [f'op_setting_{i}' for i in range(1, 4)]

    scaler = MinMaxScaler()

    df[op_cols] = scaler.fit_transform(df[op_cols])

    kmeans = KMeans(n_clusters=5, random_state=42)

    df['op_cluster'] = kmeans.fit_predict(df[op_cols])

    records = []

    for unit in df['unit'].unique():
        unit_df = df[df['unit'] == unit].copy()
        max_cycle = unit_df['cycle'].max()
        unit_df['time'] = max_cycle - unit_df['cycle']
        unit_df['event'] = 1
        records.append(unit_df)

    df_labeled = pd.concat(records, ignore_index=True)

    kmf = KaplanMeierFitter()

    kmf.fit(df_labeled['time'], df_labeled['event'])

    plt.figure(figsize=(10, 6))

    kmf.plot_survival_function(ci_show=False)

    plt.title('Kaplan-Meier Survival Function (All Engines)')

    plt.xlabel('Cycles Until Failure')

    plt.ylabel('Survival Probability')

    plt.grid(True)

    plt.tight_layout()

    plt.show()

    plt.figure(figsize=(10, 6))

    for i in range(5):
        cluster_df = df_labeled[df_labeled['op_cluster'] == i]
        kmf.fit(cluster_df['time'], cluster_df['event'], label=f'Cluster {i}')
        kmf.plot_survival_function(ci_show=False)

    plt.title('Kaplan-Meier Survival Curves by Operating Cluster')

    plt.xlabel('Cycles Until Failure')

    plt.ylabel('Survival Probability')

    plt.grid(True)

    plt.tight_layout()

    plt.legend()

    plt.show()


def prepare_data() -> None:
    model_df = df_labeled[['mean', 'std', 'skew', 'kurtosis', 'rms', 'time', 'event', 'op_cluster']].copy()

    model_df['op_cluster'] = model_df['op_cluster'].astype(str)

    cph_strat = CoxPHFitter()

    cph_strat.fit(model_df, duration_col='time', event_col='event', strata=['op_cluster'])

    cph_strat.print_summary()


def recalculate_per_cycle_features_from_sensor_value() -> None:
    features = df.apply(extract_features, axis=1)

    df_features = pd.concat([df[['unit', 'cycle']], features], axis=1)

    df_labeled = df_labeled.merge(df_features, on=['unit', 'cycle'], how='left')


def prepare_data_2() -> None:
    model_df = df_labeled[['mean', 'std', 'skew', 'kurtosis', 'rms', 'time', 'event', 'op_cluster']].copy()

    model_df['op_cluster'] = model_df['op_cluster'].astype(str)

    cph_strat = CoxPHFitter()

    cph_strat.fit(model_df, duration_col='time', event_col='event', strata=['op_cluster'])

    cph_strat.print_summary()


def notebook_step_060() -> None:
    cph_strat.print_summary()


def load_fd003_dataset_4() -> None:
    cols = ['unit', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

    df = pd.read_csv('train_FD003.txt', sep='\\s+', header=None, names=cols)

    rul = df.groupby('unit')['cycle'].max().reset_index()

    rul.columns = ['unit', 'max_cycle']

    df = df.merge(rul, on='unit')

    df['event'] = 1

    df['time'] = df['max_cycle'] - df['cycle']

    feature_cols = [f'sensor_{i}' for i in range(1, 22)]

    X = df[feature_cols].values

    durations = df['time'].values

    events = df['event'].values

    X_train, X_test, y_time_train, y_time_test, y_event_train, y_event_test = train_test_split(X, durations, events, test_size=0.2, random_state=42)

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train).astype('float32')

    X_test = scaler.transform(X_test).astype('float32')

    labtrans = LabTransDiscreteTime(50)

    y_train_disc = labtrans.fit_transform(y_time_train, y_event_train)

    y_test_disc = labtrans.transform(y_time_test, y_event_test)

    net = tt.practical.MLPVanilla(in_features=X_train.shape[1], num_nodes=[32, 32], out_features=labtrans.out_features, activation=nn.ReLU)

    model = LogisticHazard(net, tt.optim.Adam, duration_index=labtrans.cuts)

    model.fit(X_train, y_train_disc, batch_size=128, epochs=50, verbose=False)

    surv = model.predict_surv_df(X_test)

    ev = EvalSurv(surv, y_time_test, y_event_test, censor_surv='km')

    c_index = ev.concordance_td()

    print(f'LogisticHazard C-index (PyCox): {c_index:.3f}')


def pick_test_samples_to_visualize_you_can_customize() -> None:
    sample_indices = [10, 200, 400, 800]

    surv_curves = model.predict_surv_df(X_test[sample_indices])

    plt.figure(figsize=(10, 6))

    for i, idx in enumerate(sample_indices):
        surv_curves.iloc[:, i].plot(label=f'Sample {idx}')

    plt.title('Predicted Survival Curves (LogisticHazard - FD003)')

    plt.xlabel('Cycle bins (discretized time)')

    plt.ylabel('Survival Probability')

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.show()


def inspect_the_signature_of_labtransdiscretetime_to() -> None:
    signature = inspect.signature(label_transforms.LabTransDiscreteTime.__init__)

    str(signature)


def load_and_preprocess_fd003_6() -> None:
    cols = ['unit', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

    df = pd.read_csv('train_FD003.txt', sep='\\s+', header=None, names=cols)

    rul = df.groupby('unit')['cycle'].max().reset_index()

    rul.columns = ['unit', 'max_cycle']

    df = df.merge(rul, on='unit')

    df['event'] = 1

    df['time'] = df['max_cycle'] - df['cycle']

    feature_cols = [f'sensor_{i}' for i in range(1, 22)]

    X = df[feature_cols].values

    durations = df['time'].values

    events = df['event'].values

    X_train, X_test, y_time_train, y_time_test, y_event_train, y_event_test = train_test_split(X, durations, events, test_size=0.2, random_state=42)

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train).astype('float32')

    X_test = scaler.transform(X_test).astype('float32')

    selector = VarianceThreshold(threshold=0.0001)

    X_train_cox = selector.fit_transform(X_train)

    X_test_cox = selector.transform(X_test)

    selected_features = [f for f, keep in zip(feature_cols, selector.get_support()) if keep]

    cox_train_df = pd.DataFrame(X_train_cox, columns=selected_features)

    cox_train_df['time'] = y_time_train

    cox_train_df['event'] = y_event_train

    cox = CoxPHFitter()

    cox.fit(cox_train_df, duration_col='time', event_col='event')

    cox_test_df = pd.DataFrame(X_test_cox, columns=selected_features)

    cox_test_df['time'] = y_time_test

    cox_test_df['event'] = y_event_test

    risk_scores = cox.predict_partial_hazard(cox_test_df)

    c_index_cox = concordance_index(y_time_test, -risk_scores, y_event_test)

    print(f'📊 CoxPH (lifelines) C-index: {c_index_cox:.3f}')

    labtrans = LabTransDiscreteTime(50)

    y_train_disc = labtrans.fit_transform(y_time_train, y_event_train)

    y_test_disc = labtrans.transform(y_time_test, y_event_test)

    net_lhaz = tt.practical.MLPVanilla(in_features=X_train.shape[1], num_nodes=[32, 32], out_features=labtrans.out_features, activation=nn.ReLU)

    loghaz = LogisticHazard(net_lhaz, tt.optim.Adam, duration_index=labtrans.cuts)

    loghaz.fit(X_train, y_train_disc, batch_size=128, epochs=50, verbose=False)

    surv_lhaz = loghaz.predict_surv_df(X_test)

    ev_lhaz = EvalSurv(surv_lhaz, y_time_test, y_event_test, censor_surv='km')

    c_index_lhaz = ev_lhaz.concordance_td()

    print(f'📊 LogisticHazard (PyCox) C-index: {c_index_lhaz:.3f}')

    net_deepsurv = tt.practical.MLPVanilla(in_features=X_train.shape[1], num_nodes=[32, 32], out_features=1, activation=nn.ReLU)

    deepsurv = CoxPH(net_deepsurv, tt.optim.Adam)

    deepsurv.fit(X_train, (y_time_train, y_event_train), batch_size=128, epochs=50, verbose=False)

    deepsurv.compute_baseline_hazards()

    surv_ds = deepsurv.predict_surv_df(X_test)

    ev_ds = EvalSurv(surv_ds, y_time_test, y_event_test, censor_surv='km')

    c_index_ds = ev_ds.concordance_td()

    print(f'📊 DeepSurv (PyCox) C-index: {c_index_ds:.3f}')

    sample_idx = 200

    plt.figure(figsize=(10, 6))

    surv_lhaz.iloc[:, sample_idx].plot(label='LogisticHazard')

    surv_ds.iloc[:, sample_idx].plot(label='DeepSurv')

    plt.title(f'Survival Curve Comparison (Sample {sample_idx})')

    plt.xlabel('Cycle Bins (Discretized Time)')

    plt.ylabel('Survival Probability')

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.show()


def create_deep_net() -> None:
    net = tt.practical.MLPVanilla(in_features=X_train.shape[1], num_nodes=[32, 32], out_features=1, activation=nn.ReLU, dropout=0.1)

    model = CoxPH(net, tt.optim.Adam)

    model.fit(X_train, (y_time_train, y_event_train), batch_size=128, epochs=50, verbose=True)

    model.compute_baseline_hazards()

    surv_ds = model.predict_surv_df(X_test)

    ev_ds = EvalSurv(surv_ds, y_time_test, y_event_test, censor_surv='km')

    c_index_ds = ev_ds.concordance_td()

    print(f'📊 DeepSurv (CoxPH + NN) C-index: {c_index_ds:.3f}')


def set_sample_index() -> None:
    sample_idx = 200

    true_failure_time = y_time_test[sample_idx]

    surv_lhaz_trunc = surv_lhaz.iloc[surv_lhaz.index <= true_failure_time, sample_idx]

    surv_ds_trunc = surv_ds.iloc[surv_ds.index <= true_failure_time, sample_idx]

    baseline_surv = cox.baseline_survival_.squeeze()

    partial_hazard = float(risk_scores.iloc[sample_idx])

    surv_cox = baseline_surv ** partial_hazard

    surv_cox_trunc = surv_cox[surv_cox.index <= true_failure_time]

    fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    surv_lhaz_trunc.plot(ax=ax[0], label='LogisticHazard')

    surv_ds_trunc.plot(ax=ax[0], label='DeepSurv')

    ax[0].set_title('LogisticHazard vs DeepSurv')

    ax[0].set_xlabel('Time (Cycle Bins)')

    ax[0].set_ylabel('Survival Probability')

    ax[0].legend()

    ax[0].grid(True)

    surv_cox_trunc.plot(ax=ax[1], label='CoxPH')

    ax[1].set_title('CoxPH (Lifelines)')

    ax[1].set_xlabel('Time (Cycles)')

    ax[1].legend()

    ax[1].grid(True)

    plt.suptitle('Truncated Survival Curve Comparison (Sample 200)', fontsize=14)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plt.savefig('truncated_survival_curve_comparison.png')

    plt.show()


def sample_index() -> None:
    sample_idx = 200

    true_failure_time = y_time_test[sample_idx]

    display_limit = 100

    plot_until = min(true_failure_time + 10, display_limit)

    surv_lhaz_trunc = surv_lhaz[surv_lhaz.index <= plot_until].iloc[:, sample_idx]

    surv_ds_trunc = surv_ds[surv_ds.index <= plot_until].iloc[:, sample_idx]

    baseline_surv = cox.baseline_survival_.squeeze()

    partial_hazard = float(risk_scores.iloc[sample_idx])

    surv_cox = baseline_surv ** partial_hazard

    surv_cox_trunc = surv_cox[surv_cox.index <= plot_until]

    fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    surv_lhaz_trunc.plot(ax=ax[0], label='LogisticHazard')

    surv_ds_trunc.plot(ax=ax[0], label='DeepSurv')

    ax[0].axvline(true_failure_time, color='gray', linestyle='--', label='True Failure')

    ax[0].set_title('LogisticHazard vs DeepSurv')

    ax[0].set_xlabel('Time (Cycle Bins)')

    ax[0].set_ylabel('Survival Probability')

    ax[0].legend()

    ax[0].grid(False)

    surv_cox_trunc.plot(ax=ax[1], label='CoxPH')

    ax[1].axvline(true_failure_time, color='gray', linestyle='--', label='True Failure')

    ax[1].set_title('CoxPH (Lifelines)')

    ax[1].set_xlabel('Time (Cycles)')

    ax[1].legend()

    ax[1].grid(False)

    plt.suptitle('Survival Curve Comparison for Sample 200', fontsize=14)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plt.savefig('survival_curve_comparison_trimmed.png')

    plt.show()


def set_up_tufte_inspired_minimalist_style() -> None:
    plt.rcParams.update({'font.family': 'serif', 'axes.spines.right': False, 'axes.spines.top': False, 'axes.edgecolor': 'black', 'axes.linewidth': 0.8, 'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.size': 4, 'ytick.major.size': 4, 'axes.labelsize': 12, 'axes.titlesize': 13, 'legend.frameon': False})

    cols = ['unit', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

    df = pd.read_csv('train_FD003.txt', sep='\\s+', header=None, names=cols)

    rul = df.groupby('unit')['cycle'].max().reset_index()

    rul.columns = ['unit', 'max_cycle']

    df = df.merge(rul, on='unit')

    df['event'] = 1

    df['time'] = df['max_cycle'] - df['cycle']

    feature_cols = [f'sensor_{i}' for i in range(1, 22)]

    X = df[feature_cols].values

    durations = df['time'].values

    events = df['event'].values

    X_train, X_test, y_time_train, y_time_test, y_event_train, y_event_test = train_test_split(X, durations, events, test_size=0.2, random_state=42)

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train).astype('float32')

    X_test = scaler.transform(X_test).astype('float32')

    selector = VarianceThreshold(threshold=0.0001)

    X_train_cox = selector.fit_transform(X_train)

    X_test_cox = selector.transform(X_test)

    selected_features = [f for f, keep in zip(feature_cols, selector.get_support()) if keep]

    cox_train_df = pd.DataFrame(X_train_cox, columns=selected_features)

    cox_train_df['time'] = y_time_train

    cox_train_df['event'] = y_event_train

    cox = CoxPHFitter()

    cox.fit(cox_train_df, duration_col='time', event_col='event')

    cox_test_df = pd.DataFrame(X_test_cox, columns=selected_features)

    cox_test_df['time'] = y_time_test

    cox_test_df['event'] = y_event_test

    risk_scores = cox.predict_partial_hazard(cox_test_df)

    c_index_cox = concordance_index(y_time_test, -risk_scores, y_event_test)

    print(f'CoxPH (lifelines) C-index: {c_index_cox:.3f}')

    labtrans = LabTransDiscreteTime(50)

    y_train_disc = labtrans.fit_transform(y_time_train, y_event_train)

    y_test_disc = labtrans.transform(y_time_test, y_event_test)

    net_lhaz = tt.practical.MLPVanilla(in_features=X_train.shape[1], num_nodes=[32, 32], out_features=labtrans.out_features, activation=nn.ReLU)

    loghaz = LogisticHazard(net_lhaz, tt.optim.Adam, duration_index=labtrans.cuts)

    loghaz.fit(X_train, y_train_disc, batch_size=128, epochs=50, verbose=False)

    surv_lhaz = loghaz.predict_surv_df(X_test)

    ev_lhaz = EvalSurv(surv_lhaz, y_time_test, y_event_test, censor_surv='km')

    c_index_lhaz = ev_lhaz.concordance_td()

    print(f'LogisticHazard (PyCox) C-index: {c_index_lhaz:.3f}')

    net_deepsurv = tt.practical.MLPVanilla(in_features=X_train.shape[1], num_nodes=[32, 32], out_features=1, activation=nn.ReLU)

    deepsurv = CoxPH(net_deepsurv, tt.optim.Adam)

    deepsurv.fit(X_train, (y_time_train, y_event_train), batch_size=128, epochs=50, verbose=False)

    deepsurv.compute_baseline_hazards()

    surv_ds = deepsurv.predict_surv_df(X_test)

    ev_ds = EvalSurv(surv_ds, y_time_test, y_event_test, censor_surv='km')

    c_index_ds = ev_ds.concordance_td()

    print(f'DeepSurv (PyCox) C-index: {c_index_ds:.3f}')

    sample_idx = 200

    plt.figure(figsize=(10, 6))

    surv_lhaz.iloc[:, sample_idx].plot(label='LogisticHazard')

    surv_ds.iloc[:, sample_idx].plot(label='DeepSurv')

    plt.title(f'Survival Curve Comparison (Sample {sample_idx})')

    plt.xlabel('Cycle Bins (Discretized Time)')

    plt.ylabel('Survival Probability')

    plt.grid(False)

    plt.legend()

    plt.tight_layout()

    plt.show()

    fig, ax = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    surv_lhaz_trunc.plot(ax=ax[0], label='LogisticHazard', color='black', linestyle='-')

    surv_ds_trunc.plot(ax=ax[0], label='DeepSurv', color='gray', linestyle='--')

    ax[0].axvline(true_failure_time, color='black', linestyle=':', lw=1)

    ax[0].set_title('LogisticHazard vs DeepSurv')

    ax[0].set_xlabel('Cycles')

    ax[0].set_ylabel('Survival')

    ax[0].legend()

    surv_cox_trunc.plot(ax=ax[1], label='CoxPH', color='black', linestyle='-')

    ax[1].axvline(true_failure_time, color='black', linestyle=':', lw=1)

    ax[1].set_title('CoxPH')

    ax[1].set_xlabel('Cycles')

    ax[1].legend()

    plt.suptitle('Survival Curve Comparison – Sample 200', fontsize=13)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    plt.savefig('minimalist_survival_comparison.png')

    plt.show()
