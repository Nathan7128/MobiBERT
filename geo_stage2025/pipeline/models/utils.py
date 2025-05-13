import os

import sys
sys.path.append("geo_stage2025")

from transformers import PreTrainedTokenizerBase

from datasets import Dataset


from pipeline.utils import library_data_path



_current_file = os.path.dirname(__file__)
"""Path to the current file."""

models_path = os.path.join(library_data_path, "models")
"""Path to the model's storage directory."""

model_checkpoints_path = os.path.join(models_path, "model_checkpoints")
"""Path to the model's checkpoins storage directory."""
