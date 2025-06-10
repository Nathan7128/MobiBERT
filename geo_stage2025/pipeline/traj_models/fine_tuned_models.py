"""
This Python module contains the implementations of the classes that represent Hugging Face models used for fine-tuning task.
These models are implemented to process trajectory data.
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import sys
sys.path.append("geo_stage2025")
import json

from transformers import (PreTrainedModel, AutoModelForSequenceClassification, TrainingArguments)
from transformers.trainer import Trainer
from transformers.trainer_utils import EvalPrediction
from datasets import Dataset

# Internal libraries

from pipeline import hf_traj_datasets
from pipeline.traj_models import pre_trained_models
from pipeline.utils import mlflow_data_dir, get_module_classes
from pipeline.hf_traj_datasets.datasets import HuggingFaceTrajDataset
from pipeline.traj_tokenizers.tokenizers import TrajTokenizer
from pipeline.traj_models.traj_model import TrajModel
from pipeline.traj_models.pre_trained_models import TrajPreTrainedModel
from pipeline.traj_models.utils import pre_trained_models_dir, fine_tuned_models_dir, hf_model_dirname, extra_info_filename
from pipeline.traj_models.traj_mlflow import MLflowTracker
from pipeline.traj_models.traj_metrics import TrajMetric

# --------------------------------------------------------- VARIABLE DEFINITIONS -----------------------------------------------------------------------------------------------------------------------

_model_checkpoints_path = os.path.join(fine_tuned_models_dir, "checkpoints")

# --------------------------------------------------------- CLASS IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

class TrajFineTunedModel(TrajModel):

    def __init__(self, model_name : str, dataset : HuggingFaceTrajDataset = None, pre_trained_model : TrajPreTrainedModel = None):
        if pre_trained_model is None:
            raise ValueError("Error: You must specify a TrajPreTrainedModel to be fine-tuned!")
        super().__init__(model_name = model_name, dataset = dataset)

        # Directory containing the data related to this TrajFineTunedModel
        self._model_dir = os.path.join(fine_tuned_models_dir, model_name)
        # Path to the Hugging Face PreTrained model
        self._hf_model_path : str = os.path.join(self._model_dir, hf_model_dirname)
        # Path to the JSON file containing additional information about the TrajFineTunedModel instance
        self._extra_info_path = os.path.join(self._model_dir, extra_info_filename)

        # TrajPreTrainedModel (instance) to be fine-tuned
        self._pre_trained_model = pre_trained_model

        # Load the pre-trained model to be fine-tuned
        self._model = self._load_pre_trained_model()
        # Key model parameters specified during pre-trained model configuration
        self._model_params = pre_trained_model.get_model_params(choice = "Configured")

        # HuggingFaceTrajDataset use to fine-tune the pre-trained model
        self._dataset = dataset
        # Dataset used to train the model
        self._train_dataset : Dataset = None
        # Dataset used for model evaluation
        self._eval_dataset : Dataset = None
        # Dataset used to test the model
        self._test_dataset : Dataset = None
        
        # Tokenizer used to preprocess the dataset
        self._tokenizer = pre_trained_model.get_traj_tokenizer()

        # List of metrics (TrajMetric instances) used for model evaluation during training
        self._eval_metrics : list[TrajMetric] = None

        
    @staticmethod
    def load_from_file(model_dir):
        if not(os.path.exists(model_dir)):
            raise FileNotFoundError("Error: No TrajFineTunedModel is stored here!")
    
        extra_info_path = os.path.join(model_dir, extra_info_filename)
        with open(extra_info_path, "r") as f:
            extra_info = json.load(f)

        model_classes = get_module_classes(sys.modules[__name__])
        model_class : type[TrajFineTunedModel] = model_classes[extra_info["class"]]

        dataset_dir = extra_info["dataset_dir"]
        if os.path.exists(dataset_dir):
            dataset = HuggingFaceTrajDataset.load_from_file(dataset_dir = dataset_dir)
        else :
            dataset_name = extra_info["dataset_name"]
            dataset_classes = get_module_classes(hf_traj_datasets)
            dataset_class : type[HuggingFaceTrajDataset] = dataset_classes[extra_info["dataset_class"]]
            dataset = dataset_class(dataset_name = dataset_name)

        pre_trained_model_dir = extra_info["pre_trained_model_dir"]
        if os.path.exists(pre_trained_model_dir):
            pre_trained_model = TrajPreTrainedModel.load_from_file(model_dir = pre_trained_model_dir)
        else :
            pre_trained_model_name = extra_info["pre_trained_model_name"]
            pre_trained_model_classes = get_module_classes(pre_trained_models)
            pre_trained_model_class : type[TrajPreTrainedModel] = pre_trained_model_classes[extra_info["pre_trained_model_class"]]
            pre_trained_model = pre_trained_model_class(model_name = pre_trained_model_name, d)

        traj_model = model_class(model_name = extra_info["name"], dataset = dataset, tokenizer = tokenizer)
        hf_model_path = os.path.join(model_dir, hf_model_dirname)
        traj_model._model = AutoModelForPreTraining.from_pretrained(pretrained_model_name_or_path = hf_model_path)
        traj_model._model_params = extra_info["model_params"]
        

    def save(self):
        super().save()

        model_info = {
            "name" : self._name,
            "model_params" : self._model_params,
            "dataset_dir" : self._dataset.get_dir(),
            "dataset_name" : self._dataset.get_name(),
            "dataset_class" : self._dataset.__class__.__name__,
            "pre_trained_model_dir" : self._pre_trained_model.get_dir(),
            "pre_trained_model_name" : self._pre_trained_model.get_name(),
            "pre_trained_model_class" : self._pre_trained_model.__class__.__name__,
        }

        with open(self._extra_info_path, "w") as file:
            json.dump(obj = model_info, fp = self._extra_info_path)


    def _load_pre_trained_model(self) :
        hf_pre_trained_model_path = os.path.join(self._pre_trained_model.get_dir(), hf_model_dirname)
        hf_model : PreTrainedModel = AutoModelForSequenceClassification.from_pre_trained(
            pre_trained_model_name_or_path = hf_pre_trained_model_path,
            num_labels = self._dataset.get_nb_users(),
            id2label = self._dataset.get_ids_to_labels(),
            label2id = self._dataset.get_labels_to_ids(),
            output_attentions = False
        )

        return hf_model
    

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
        self._mlflow_tracker.setup(experiment_name = "Fine-tuned Models", tracking_data_path = mlflow_data_dir)

        self._list_trackers.append("mlflow")
        


class DebertaTrajFineTuned(TrajFineTunedModel):

    def __init__(self, model_name : str, dataset : HuggingFaceTrajDataset, tokenizer : TrajTokenizer):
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