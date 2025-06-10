"""
This Python module contains the implementations of the classes that represent Hugging Face models used for fine-tuning task.
These models are implemented to process trajectory data.
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

from functools import partial

import sys
sys.path.append("geo_stage2025")

from transformers import (PreTrainedModel, AutoModelForSequenceClassification, TrainingArguments)
from transformers.trainer import Trainer
from transformers.trainer_utils import EvalPrediction

from datasets import Dataset


# Internal libraries

from pipeline.models.traj_model import TrajModel
from pipeline.hf_traj_datasets.datasets import HuggingFaceDataset
from pipeline.traj_tokenizers.tokenizers import TrajTokenizer
from pipeline.models.utils import pretrained_models_path, finetuned_models_path
from pipeline.utils import mlfow_data_path
from pipeline.models.traj_mlflow import MLflowTracker
from pipeline.models.traj_metrics import TrajMetric

# --------------------------------------------------------- VARIABLE DEFINITIONS -----------------------------------------------------------------------------------------------------------------------

_model_checkpoints_path = os.path.join(finetuned_models_path, "checkpoints")

# --------------------------------------------------------- CLASS IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

class TrajFineTuner(TrajModel):

    def __init__(self, model_name : str, dataset : HuggingFaceDataset):
        """_summary_

        Args:
            model_name (str): _description_
            dataset (HuggingFaceDataset): _description_
            tokenizer (TrajTokenizer): _description_
        """
        super().__init__(model_name = model_name, dataset = dataset, tokenizer = tokenizer)

        # Path to the fine-tuned model
        self._model_path = os.path.join(finetuned_models_path, model_name)
        # Path to the pre-trained model to be fine-tuned
        self._pretrained_model_path = os.path.join(pretrained_models_path, model_name)

        # Load the pre-trained model to be fine-tuned
        self._model = self._load_pretrained_model()

        # Dataset used to train the model
        self._train_dataset : Dataset = None
        # Dataset used for model evaluation
        self._eval_dataset : Dataset = None
        # Dataset used to test the model
        self._test_dataset : Dataset = None

        # List of metrics (TrajMetric instances) used for model evaluation during training
        self._eval_metrics : list[TrajMetric] = None


    # Load the Hugging Face PreTrainedModel using the specified pre-trained model name
    def _load_pretrained_model(self) -> PreTrainedModel :
        if not os.path.exists(self._pretrained_model_path):
            raise FileExistsError("Error: The specified pre-trained model does not exist in your local data!")
        
        return AutoModelForSequenceClassification.from_pretrained(
            pretrained_model_name_or_path = self._pretrained_model_path,
            num_labels = self._dataset.get_nb_users(),
            id2label = self._dataset.get_ids_to_labels(),
            label2id = self._dataset.get_labels_to_ids(),
            output_attentions = False
        )
    

    def set_eval_metrics(self, list_metrics: list[TrajMetric] = None):
        self._eval_metrics = list_metrics
    

    def _get_compute_metrics_fn(self):
        def compute_metrics(eval_pred: EvalPrediction):
            dict_metrics = {}
            for traj_metric in self._eval_metrics :
                metric_name = traj_metric.get_name()
                metric_result = traj_metric.compute(eval_pred)
                dict_metrics[metric_name] = metric_result
            return dict_metrics
            
        return compute_metrics


    def config_mlflow(self, params_to_log : dict[str] = {}, track_loss = True, system_metrics = True):
        if self._trainer is None :
            raise ValueError('Error: you must configure the training of your model ("config_training" method) before configuring MLflow.')

        loss = "eval_loss" if track_loss else None

        tracking_metrics = [loss] + ["eval_" + metric.get_name() for metric in self._eval_metrics]
        tracking_metrics = [metric for metric in tracking_metrics if metric is not None]

        # Create and set up the MLflowTracker instance with the configuration specified by the user
        self._mlflow_tracker = MLflowTracker(trainer = self._trainer, params_to_log = params_to_log, tracking_metrics = tracking_metrics,
                                             system_metrics = system_metrics, tracking_name = self._name)
        self._mlflow_tracker.setup(experiment_name = "Fine-tuned Models", tracking_data_path = mlfow_data_path)

        self._list_trackers.append("mlflow")
        


class TrajFineTunerDeberta(TrajFineTuner):

    def __init__(self, model_name : str, dataset : HuggingFaceDataset, tokenizer : TrajTokenizer):
        super().__init__(model_name, dataset, tokenizer)


    def _process_data(self):
        self._processed_dataset = self._tokenizer.tokenize_dataset(dataset = self._dataset.get_hf_dataset())

        labels_to_ids = self._dataset._labels_to_ids
        self._processed_dataset = self._processed_dataset.map(lambda x: {'label': labels_to_ids[x['label']]})

    
    def _split_dataset(self, train_size = 0.6, eval_size = 0.2, test_size = 0.2):
        """_summary_

        Args:
            train_size (float, optional): _description_. Defaults to 0.6.
            eval_size (float, optional): _description_. Defaults to 0.2.
            test_size (float, optional): _description_. Defaults to 0.2.
        """
        if self._processed_dataset is None :
            raise ValueError("Error: you must process your dataset before splitting it!")
        
        if train_size + eval_size + test_size != 1:
            raise ValueError("Error: the sum of the train, eval, and test sizes must be equal to 1!")
        
        splitted_dataset = self._processed_dataset.train_test_split(train_size = train_size)
        self._train_dataset = splitted_dataset["train"]

        new_eval_size = eval_size/(eval_size + test_size)
        splitted_test_dataset = splitted_dataset["test"].train_test_split(train_size = new_eval_size)
        self._eval_dataset = splitted_test_dataset["train"]
        self._train_dataset = splitted_test_dataset["test"]
        

    def config_training(self, learning_rate = 2e-5, nb_epochs = 8, weight_decay = 0.01, train_size = 0.6,
                        eval_size = 0.2, test_size = 0.2, train_batch_size = 64, eval_batch_size = 16):
        
        # Configure the traning arguments used to create the Trainer instance
        training_args = TrainingArguments(
            output_dir = os.path.join(_model_checkpoints_path, self._name),
            learning_rate = learning_rate,
            per_device_train_batch_size = train_batch_size,
            per_device_eval_batch_size = eval_batch_size,
            num_train_epochs = nb_epochs,
            weight_decay = weight_decay,
            eval_strategy = "steps",
            eval_steps = 20,
            save_strategy = "steps",
            load_best_model_at_end = True,
            report_to = self._list_trackers,
        )

        # Preprocess the dataset before passing it to the model Trainer
        self._process_data()

        # Split the dataset into train, evaluation and test datasets
        self._split_dataset(train_size = train_size, eval_size = eval_size, test_size = test_size)

        # Create the model Trainer instance
        self._trainer = Trainer(
            model = self._model,
            args = training_args,
            train_dataset = self._train_dataset,
            eval_dataset = self._eval_dataset,
            processing_class = self._tokenizer,
            compute_metrics = self._get_compute_metrics_fn() if self._eval_metrics is not None else None,
        )