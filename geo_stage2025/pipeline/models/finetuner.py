"""
This Python module contains the implementation of the custom Hugging Face datasets used to train our Deep Learning models.
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch

from abc import abstractmethod, ABC

import sys
sys.path.append("geo_stage2025")

from transformers import PreTrainedModel, AutoModelForSequenceClassification


# Internal libraries

from pipeline.hf_datasets.datasets import HuggingFaceDataset
from pipeline.traj_tokenizers.tokenizers import TrajTokenizer
from pipeline.models.utils import pretrained_models_path, finetuned_models_path

# --------------------------------------------------------- CLASS IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

# 1) Load dataset
# 2) Load tokenizer
# 3) Process data
# 4) Process labels column
# 5) Split dataset
# 6) Load pre-trained model (should use the same model name for pre-training and fine-tuning)
# 7) Config training
# 8) Config MLflow (params and metrics)
# 9) Train model
# 10) Evaluate model

class TrajFineTuner(ABC):

    def __init__(self, model_name : str, pretrained_model_name : str, training_dataset : HuggingFaceDataset, tokenizer : TrajTokenizer):
        self._model_name = model_name
        self._model_path = os.path.dirname(finetuned_models_path, model_name)
        self._pretrained_model_path = os.path.join(pretrained_models_path, pretrained_model_name)
        self._pretrained_model = self._load_pretrained_model()
        self._training_dataset = training_dataset
        self._tokenizer = tokenizer

    # Load the Hugging Face PreTrainedModel using the specified pre-trained model name
    def _load_pretrained_model(self) :
        if not os.path.exists(self._pretrained_model_path):
            raise FileExistsError("Error : The specified pre-trained model does not exist in your local data!")
        
        return AutoModelForSequenceClassification.from_pretrained(
            pretrained_model_name_or_path = self._pretrained_model_path,
            num_labels = self._training_dataset.get_nb_users(),
            id2label = 
        )