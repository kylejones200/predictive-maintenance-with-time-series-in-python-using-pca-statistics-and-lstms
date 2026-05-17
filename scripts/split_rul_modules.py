#!/usr/bin/env python3
"""Split predictive_maintenance_RUL.py into focused rul/ package modules."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "predictive_maintenance_RUL.py"
OUT = ROOT / "rul"

CLASS_TO_MODULE = {
    "CORALModel": "models",
    "CORNModel": "models",
    "CornModel": "models",
    "HealthLSTM": "models",
    "HealthLSTMOrdinal": "models",
    "LSTMBackbone": "models",
    "LSTMPredictor": "models",
    "MSEModel": "models",
    "OrdinalLogitWrapper": "models",
    "ScalarRegression": "models",
    "TurbofanDataset": "datasets",
    "TurbofanOrdinalDataset": "datasets",
}

FUNC_TO_MODULE = {
    "categorize_rul": "labels",
    "extract_features": "labels",
    "action_policy": "policy",
    "decide": "policy",
    "estimate_cost": "policy",
    "expected_loss": "policy",
    "failure_risk": "policy",
    "dataloader_to_numpy": "inference",
    "get_corn_preds": "inference",
    "get_lstm_preds": "inference",
    "predict_distress_risk": "inference",
    "get_state_blocks": "transitions",
    "get_transitions": "transitions",
    "transition_deltas": "transitions",
    "shade_regions": "transitions",
    "train": "training",
    "train_model": "training",
}

STEP_GROUPS: dict[str, set[str]] = {
    "intro": {
        "notebook_step_001",
        "pip_install_mord_quiet_jupyter_only",
        "ar_1_latent_process",
    },
    "macro": {
        "download_from_fred_via_pandas_datareader_or_use",
        "replace_this_with_your_actual_fred_api_key",
        "download_consumer_sentiment_index_from_fred",
        "notebook_step_009",
        "notebook_step_010",
        "step_1_load_and_clean_the_data",
        "step_1_load_data",
        "notebook_step_013",
        "notebook_step_014",
        "notebook_step_015",
        "notebook_step_016",
        "notebook_step_017",
        "this_works_for_categoricalhmm_from_hmmlearn_0_3",
        "notebook_step_019",
    },
    "fd003": {
        "load_fd003_dataset",
        "notebook_step_021",
        "load_fd003_dataset_2",
        "load_and_preprocess",
        "ordinal_health_state_prediction_fd003_benchmark",
        "load_and_preprocess_fd003",
        "lstm_based_predictor",
        "notebook_step_029",
        "load_fd003_and_process",
    },
    "models_eval": {
        "assumes_coral_model_is_trained_and_available",
        "load_trained_models_coral_model_corn_model_mse_m",
        "load_and_preprocess_2",
        "notebook_step_034",
        "notebook_step_035",
        "rerun_cleanly_without_re_importing_torch_already",
        "notebook_step_039",
        "notebook_step_041",
        "notebook_step_042",
    },
    "policy_simulation": {
        "compute_average_transition_deltas_across_all_eng",
        "simulate_a_policy_evaluation_using_real_healthst",
        "compute_a_no_action_baseline_where_all_predictio",
        "simulate_health_states_0_healthy_1_warning_2_dis",
    },
    "ensemble": {
        "load_and_preprocess_fd003_2",
        "load_and_preprocess_fd003_3",
        "load_fd003_dataset_3",
        "full_ensemble_pipeline_for_ordered_health_state",
        "full_ensemble_pipeline_for_ordered_health_state_2",
        "load_and_preprocess_fd003_4",
        "load_fd003_data",
        "load_fd003",
    },
    "survival": {
        "use_previously_created_df_labeled",
        "group_by_rms_or_any_other_feature",
        "notebook_step_055",
        "load_and_preprocess_fd003_5",
        "prepare_data",
        "recalculate_per_cycle_features_from_sensor_value",
        "prepare_data_2",
        "notebook_step_060",
        "load_fd003_dataset_4",
        "pick_test_samples_to_visualize_you_can_customize",
        "inspect_the_signature_of_labtransdiscretetime_to",
        "load_and_preprocess_fd003_6",
        "create_deep_net",
        "set_sample_index",
        "sample_index",
        "set_up_tufte_inspired_minimalist_style",
    },
}

MAIN_ORDER = [
    "notebook_step_001",
    "pip_install_mord_quiet_jupyter_only",
    "ar_1_latent_process",
    "download_from_fred_via_pandas_datareader_or_use",
    "replace_this_with_your_actual_fred_api_key",
    "download_consumer_sentiment_index_from_fred",
    "notebook_step_009",
    "notebook_step_010",
    "step_1_load_and_clean_the_data",
    "step_1_load_data",
    "notebook_step_013",
    "notebook_step_014",
    "notebook_step_015",
    "notebook_step_016",
    "notebook_step_017",
    "this_works_for_categoricalhmm_from_hmmlearn_0_3",
    "notebook_step_019",
    "load_fd003_dataset",
    "notebook_step_021",
    "load_fd003_dataset_2",
    "load_and_preprocess",
    "ordinal_health_state_prediction_fd003_benchmark",
    "load_and_preprocess_fd003",
    "lstm_based_predictor",
    "notebook_step_029",
    "load_fd003_and_process",
    "assumes_coral_model_is_trained_and_available",
    "load_trained_models_coral_model_corn_model_mse_m",
    "load_and_preprocess_2",
    "notebook_step_034",
    "notebook_step_035",
    "compute_average_transition_deltas_across_all_eng",
    "simulate_a_policy_evaluation_using_real_healthst",
    "rerun_cleanly_without_re_importing_torch_already",
    "notebook_step_039",
    "compute_a_no_action_baseline_where_all_predictio",
    "notebook_step_041",
    "notebook_step_042",
    "simulate_health_states_0_healthy_1_warning_2_dis",
    "load_and_preprocess_fd003_2",
    "load_and_preprocess_fd003_3",
    "load_fd003_dataset_3",
    "full_ensemble_pipeline_for_ordered_health_state",
    "full_ensemble_pipeline_for_ordered_health_state_2",
    "load_and_preprocess_fd003_4",
    "load_fd003_data",
    "load_fd003",
    "use_previously_created_df_labeled",
    "group_by_rms_or_any_other_feature",
    "notebook_step_055",
    "load_and_preprocess_fd003_5",
    "prepare_data",
    "recalculate_per_cycle_features_from_sensor_value",
    "prepare_data_2",
    "notebook_step_060",
    "load_fd003_dataset_4",
    "pick_test_samples_to_visualize_you_can_customize",
    "inspect_the_signature_of_labtransdiscretetime_to",
    "load_and_preprocess_fd003_6",
    "create_deep_net",
    "set_sample_index",
    "sample_index",
    "set_up_tufte_inspired_minimalist_style",
]

CMAPSS_HEADER = '''"""CMAPSS FD003 constants and shared loading helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

CMAPSS_COLUMNS = (
    ["unit", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]


def load_fd003_train(
    path: str = "train_FD003.txt",
    *,
    scale_sensors: bool = True,
) -> tuple[pd.DataFrame, MinMaxScaler | None]:
    """Load NASA CMAPSS FD003 training data with RUL and health states."""
    df = pd.read_csv(path, sep=r"\\s+", header=None, names=CMAPSS_COLUMNS)
    rul = df.groupby("unit")["cycle"].max().reset_index()
    rul.columns = ["unit", "max_cycle"]
    df = df.merge(rul, on="unit")
    df["RUL"] = df["max_cycle"] - df["cycle"]
    from rul.labels import categorize_rul

    df["HealthState"] = df["RUL"].apply(categorize_rul)
    scaler = None
    if scale_sensors:
        scaler = MinMaxScaler()
        df[SENSOR_COLUMNS] = scaler.fit_transform(df[SENSOR_COLUMNS])
    return df, scaler
'''

INTERNAL_IMPORTS = {
    "models": "from rul.models import *  # noqa: F403",
    "datasets": "from rul.datasets import TurbofanDataset, TurbofanOrdinalDataset",
    "labels": "from rul.labels import categorize_rul, extract_features",
    "policy": "from rul.policy import *  # noqa: F403",
    "inference": "from rul.inference import *  # noqa: F403",
    "training": "from rul.training import train, train_model",
    "transitions": "from rul.transitions import *  # noqa: F403",
    "cmapss": "from rul.cmapss import CMAPSS_COLUMNS, SENSOR_COLUMNS, load_fd003_train",
}


def slice_nodes(src: str, nodes: list[ast.AST]) -> str:
    lines = src.splitlines(keepends=True)
    chunks = ["".join(lines[n.lineno - 1 : n.end_lineno]) for n in nodes]
    return "\n\n".join(chunks)


def patch_sensor_cols(code: str) -> str:
    code = code.replace("sensor_cols", "SENSOR_COLUMNS")
    code = re.sub(
        r"sensor_cols = \[f'sensor_\{i\}' for i in range\(1, 22\)\]\n\n?",
        "",
        code,
    )
    return code


def build_module(name: str, body: str, extra_imports: list[str]) -> str:
    header = f'"""{name.replace("_", " ").title()} for the predictive maintenance RUL notebook."""\n\nfrom __future__ import annotations\n\n'
    imports = "\n".join(extra_imports)
    if imports:
        imports += "\n\n"
    return header + imports + body.rstrip() + "\n"


def main() -> None:
    src = SOURCE.read_text()
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    import_block = "".join(lines[:64]).split('"""', 2)[-1]
    if import_block.startswith("\n"):
        import_block = import_block.lstrip("\n")

    classes: dict[str, ast.ClassDef] = {}
    funcs: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes[node.name] = node
        elif isinstance(node, ast.FunctionDef):
            funcs[node.name] = node

    OUT.mkdir(exist_ok=True)
    (OUT / "steps").mkdir(exist_ok=True)

    # Core modules
    by_mod: dict[str, list[ast.AST]] = {}
    for cname, mod in CLASS_TO_MODULE.items():
        by_mod.setdefault(mod, []).append(classes[cname])
    for fname, mod in FUNC_TO_MODULE.items():
        by_mod.setdefault(mod, []).append(funcs[fname])

    module_extra: dict[str, list[str]] = {
        "models": ["import torch", "import torch.nn as nn", "from coral_pytorch.layers import CoralLayer", "from torchordinal.models import OrdinalLogisticModel"],
        "datasets": [
            "import numpy as np",
            "import torch",
            "from torch.utils.data import Dataset",
            "from rul.cmapss import SENSOR_COLUMNS",
        ],
        "labels": [
            "import numpy as np",
            "import pandas as pd",
            "from scipy.stats import kurtosis, skew",
            "from rul.cmapss import SENSOR_COLUMNS",
        ],
        "policy": [],
        "inference": [
            "import numpy as np",
            "import torch",
            "from coral_pytorch.dataset import corn_label_from_logits",
            "from rul.cmapss import SENSOR_COLUMNS",
        ],
        "training": ["import torch"],
        "transitions": ["from collections import defaultdict"],
    }

    for mod, nodes in by_mod.items():
        body = slice_nodes(src, nodes)
        if mod == "datasets":
            body = patch_sensor_cols(body)
        if mod == "labels":
            body = patch_sensor_cols(body)
        if mod == "inference":
            body = patch_sensor_cols(body)
        if mod == "training":
            body = body.replace("def train(model, loss_fn, output_fn, epochs=10):", "def train(model, loss_fn, output_fn, loader, epochs=10):")
            body = body.replace("def train_model(model, loss_fn, transform_output=None, epochs=20):", "def train_model(model, loss_fn, loader, transform_output=None, epochs=20):")
        path = OUT / f"{mod}.py"
        path.write_text(build_module(mod, body, module_extra.get(mod, [])))

    (OUT / "cmapss.py").write_text(CMAPSS_HEADER)

    # Step modules
    name_to_group: dict[str, str] = {}
    for group, names in STEP_GROUPS.items():
        for n in names:
            name_to_group[n] = group

    step_nodes: dict[str, list[ast.FunctionDef]] = {}
    for fname, node in funcs.items():
        if fname == "main" or fname in FUNC_TO_MODULE:
            continue
        group = name_to_group.get(fname, "fd003")
        step_nodes.setdefault(group, []).append(node)

    step_imports = """import inspect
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
"""

    for group, nodes in step_nodes.items():
        body = patch_sensor_cols(slice_nodes(src, nodes))
        path = OUT / "steps" / f"{group}.py"
        doc = f'"""Notebook sections: {group.replace("_", " ")}."""\n\nfrom __future__ import annotations\n\n'
        path.write_text(doc + step_imports + "\n" + body.rstrip() + "\n")

    # steps/__init__.py
    step_exports = []
    for group in STEP_GROUPS:
        names = sorted(STEP_GROUPS[group], key=lambda n: MAIN_ORDER.index(n) if n in MAIN_ORDER else 999)
        step_exports.append(f"from rul.steps.{group} import {', '.join(names)}")
    steps_init = '"""Ordered notebook pipeline steps."""\n\nfrom __future__ import annotations\n\n' + "\n".join(step_exports) + "\n\nPIPELINE = [\n"
    steps_init += ",\n".join(f"    {n}" for n in MAIN_ORDER) + "\n]\n"
    (OUT / "steps" / "__init__.py").write_text(steps_init)

    # rul/__init__.py
    (OUT / "__init__.py").write_text(
        '"""Predictive maintenance RUL notebook code split by concern."""\n\nfrom rul.steps import PIPELINE\n\n__all__ = ["PIPELINE"]\n'
    )

    # Thin entrypoint
    entry = '''"""Generated from Jupyter notebook: predictive_maintenance_RUL

Run the full notebook pipeline or import focused modules from ``rul``.
"""
from __future__ import annotations

from rul.steps import PIPELINE


def main() -> None:
    for step in PIPELINE:
        step()


if __name__ == "__main__":
    main()
'''
    SOURCE.write_text(entry)
    print(f"Wrote package under {OUT}")
    print(f"Replaced {SOURCE.name} with thin entrypoint ({len(entry)} bytes)")


if __name__ == "__main__":
    main()
