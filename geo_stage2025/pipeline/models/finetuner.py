"""
This Python module contains the implementation of the custom Hugging Face datasets used to train our Deep Learning models.
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch

from functools import partial

from abc import abstractmethod, ABC

import sys
sys.path.append("geo_stage2025")

from transformers import (PreTrainedModel, AutoModelForSequenceClassification, TrainingArguments)
from transformers.trainer import Trainer

from datasets import Dataset


# Internal libraries

from pipeline.hf_datasets.datasets import HuggingFaceDataset
from pipeline.traj_tokenizers.tokenizers import TrajTokenizer
from pipeline.models.utils import pretrained_models_path, finetuned_models_path, compute_metrics
from pipeline.utils import mlfow_data_path
from pipeline.models.traj_mlflow import MLflowTracker
from pipeline.models.traj_metrics import TrajMetric

# --------------------------------------------------------- VARIABLE DEFINITIONS -----------------------------------------------------------------------------------------------------------------------

_model_checkpoints_path = os.path.join(finetuned_models_path, "checkpoints")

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

    def __init__(self, model_name : str, pretrained_model_name : str, dataset : HuggingFaceDataset, tokenizer : TrajTokenizer):
        self._name = model_name
        self._model_path = os.path.dirname(finetuned_models_path, model_name)
        self._pretrained_model_path = os.path.join(pretrained_models_path, pretrained_model_name)
        self._model = self._load_pretrained_model()
        self._dataset = dataset
        self._train_dataset : Dataset = None
        self._eval_dataset : Dataset = None
        self._test_dataset : Dataset = None
        self._tokenizer = tokenizer
        self._trainer : Trainer = None

    # Load the Hugging Face PreTrainedModel using the specified pre-trained model name
    def _load_pretrained_model(self) -> PreTrainedModel :
        if not os.path.exists(self._pretrained_model_path):
            raise FileExistsError("Error : The specified pre-trained model does not exist in your local data!")
        
        return AutoModelForSequenceClassification.from_pretrained(
            pretrained_model_name_or_path = self._pretrained_model_path,
            num_labels = self._dataset.get_nb_users(),
            id2label = self._dataset.get_ids_to_labels(),
            label2id = self._dataset.get_labels_to_ids(),
            output_attentions = False
        )


    @abstractmethod
    def _process_data(self):
        pass


    @abstractmethod
    def config_training(self):
        pass


    def config_mlflow(self, model_params : list[str] = [], track_loss = True, system_metrics = True):
        if self._trainer is None :
            raise ValueError('Error : you must configure the training of your model ("config_training" method) before configuring MLflow.')

        # Check whether the elements of model_params are included in the available model parameters
        for params in model_params :
            if params not in self._model.config :
                raise ValueError(f"Error : {params} is not included in the model's parameters!")

        loss = "loss" if track_loss else None

        # Create and set up the MLflowTracker instance with the configuration specified by the user
        self._mlflow_tracker = MLflowTracker(trainer = self._trainer, model_params = model_params, tracking_metrics = loss,
                                             system_metrics = system_metrics, tracking_name = self._name)
        self._mlflow_tracker.setup(experiment_name = "Pre-trained Models", tracking_data_path = mlfow_data_path,
                                   host = "127.0.0.1", port = "8080")
        


class TrajFineTunerDeberta(TrajFineTuner):

    def __init__(self, model_name : str, pretrained_model_name : str, dataset : HuggingFaceDataset, tokenizer : TrajTokenizer):
        super().__init__(model_name, pretrained_model_name, dataset, tokenizer)


    def _process_data(self):
        


    def config_training(self, use_mlflow = True, list_metrics : list[TrajMetric] = [], learning_rate = 2e-5,
                        nb_epochs = 8, weight_decay = 0.01, train_batch_size = 64, eval_batchs_size = 16):
        
        compute_metrics_func = partial(compute_metrics, list_metrics = list_metrics)

        training_args = TrainingArguments(
            output_dir = os.path.join(_model_checkpoints_path, self._name),
            learning_rate = learning_rate,
            per_device_train_batch_size = train_batch_size,
            per_device_eval_batch_size = eval_batchs_size,
            num_train_epochs = nb_epochs,
            weight_decay = weight_decay,
            eval_strategy = "steps",
            eval_steps = 20,
            save_strategy = "steps",
            load_best_model_at_end = True,
            report_to = "mlflow" if use_mlflow else None,
        )

        self._trainer = Trainer(
            model = self._model,
            args = training_args,
            train_dataset = self._train_dataset,
            eval_dataset = self._eval_dataset,
            processing_class = self._tokenizer,
            compute_metrics = compute_metrics_func,
        )