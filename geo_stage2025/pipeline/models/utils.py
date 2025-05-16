"""
This Python module contains variables, functions, and other elements that may be useful for modules included in the "models" part of the library.
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

import os

import sys
sys.path.append("geo_stage2025")

from transformers.trainer_utils import EvalPrediction

# Internal libraries

from pipeline.utils import library_data_path
from pipeline.models.traj_metrics import TrajMetric

# --------------------------------------------------------- VARIABLE DEFINITIONS -----------------------------------------------------------------------------------------------------------------------

models_path = os.path.join(library_data_path, "models")
"""Path to the model's storage directory."""

pretrained_models_path = os.path.join(models_path, "pretrained_models")
"""Path to the pre-trained model's storage directory."""

finetuned_models_path = os.path.join(models_path, "finetuned_models")
"""Path to the fine-tuned model's storage directory."""

# --------------------------------------------------------- FUNCTION IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

def compute_metrics(eval_pred : EvalPrediction, list_metrics : list[TrajMetric] = []):
    dict_metrics = {}
    for traj_metric in list_metrics :
        metric_name = traj_metric.get_name()
        metric_result = traj_metric.compute(eval_pred)
        dict_metrics[metric_name] = metric_result
    return dict_metrics