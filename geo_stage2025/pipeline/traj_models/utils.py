"""
This Python module contains variables, functions, and other elements that may be useful for modules included in the "models" part of the library.
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

import os

from transformers.trainer_utils import EvalPrediction

# Internal libraries

import sys
sys.path.append("geo_stage2025")

from pipeline.utils import library_data_dir
from pipeline.traj_models.traj_metrics import TrajMetric

# --------------------------------------------------------- VARIABLE DEFINITIONS -----------------------------------------------------------------------------------------------------------------------

models_dir = os.path.join(library_data_dir, "traj_models")
"""Directory containing all data related to the TrajModel."""

pre_trained_models_dir = os.path.join(models_dir, "pre_trained_models")
"""Directory containing all data related to the TrajPreTrained models."""

fine_tuned_models_dir = os.path.join(models_dir, "fine_tuned_models")
"""Directory containing all data related to the TrajFineTuned models."""

hf_model_dirname = "hf_model"
"""Name of the directory containing the Hugging Face model."""

extra_info_filename = "extra_info.json"
"""Name of the file containing extra information about the TrajModel instance."""

# --------------------------------------------------------- FUNCTION IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

def compute_metrics(eval_pred : EvalPrediction, list_metrics : list[TrajMetric] = []):
    dict_metrics = {}
    for traj_metric in list_metrics :
        metric_name = traj_metric.get_name()
        metric_result = traj_metric.compute(eval_pred)
        dict_metrics[metric_name] = metric_result
    return dict_metrics