"""
This Python module contains variables, functions, and other elements that may be useful for modules included in the "models" part of the library.
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

import os

import sys
sys.path.append("geo_stage2025")


# Internal libraries

from pipeline.utils import library_data_path

# --------------------------------------------------------- VARIABLE DEFINITIONS -----------------------------------------------------------------------------------------------------------------------

models_path = os.path.join(library_data_path, "models")
"""Path to the model's storage directory."""

pretrained_models_path = os.path.join(models_path, "pretrained_models")
"""Path to the pre-trained model's storage directory."""

finetuned_models_path = os.path.join(models_path, "finetuned_models")
"""Path to the fine-tuned model's storage directory."""