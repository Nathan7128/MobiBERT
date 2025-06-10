"""
This Python module contains the implementation of the base class that represents a Hugging Face dataset used to process trajectory data.
This class serves as a template for all other classes of our library that represent more specific Hugging Face models
(Roberta for pre-training task, Deberta for fine-tuning, etc.).
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

from abc import ABC, abstractmethod

import os, sys

import json

from datasets import Dataset

from transformers import PreTrainedModel
from transformers.trainer import Trainer

import torch


# Internal libraries

from pipeline.utils import get_module_classes
from pipeline.hf_traj_datasets.datasets import HuggingFaceTrajDataset
from pipeline.traj_tokenizers.tokenizers import TrajTokenizer
from pipeline.models.traj_mlflow import MLflowTracker

# --------------------------------------------------------- CLASS IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

class TrajModel(ABC):

    def __init__(self, model_name : str, dataset : HuggingFaceTrajDataset = None):
        """Class that represents a Hugging Face model used for trajectory data processing.

        This class allows to implement various model architectures with different hyperparameters (e.g., Roberta, Deberta, etc.).  
        The models can be saved and retrieved (after being trained) in the library data storage using their "model_name".  
        Before training your model, you should configure its architecture using the "config_model" method
        and its training using "config_training".  
        Optionally, you can also configure a Tracker for your model training, such as MLflow ("config_mlflow" method).

        Args:
            model_name (str): Name used to store the model in the local library data storage
            dataset (HuggingFaceTrajDataset, optional): Dataset used to train the model. The input data should not be preprocessed (padded, truncated, etc.).
                In fact, the dataset should only include at least a "text" column containing the text sequences used to train the model. Defaults to None.
        """
        if dataset is None:
            raise ValueError("Error: You must specify a HuggingFaceTrajDataset to instantiate your model!")

        # Name of the model used to store it in the models folder.
        self._name = model_name
        # Path to the model
        self._model_path : str = None
        # JSON file containing additional information about the TrajModel instance
        self._extra_info_path = os.path.join(self._model_path, "extra_info.json")

        # Model architecture
        self._model : PreTrainedModel = None
        # Hugging Face Trainer used for model training and saving
        self._trainer : Trainer = None

        # "Raw" HuggingFaceTrajDataset used to train the model
        self._dataset = dataset
        # Processed Hugging Face dataset, ready to be used by the model
        self._processed_dataset : Dataset = None
        
        # Tokenizer used to preprocess the dataset
        self._tokenizer = None

        # MLflowTracker instance, used to track model training
        self._mlflow_tracker : MLflowTracker = None
        # List of trackers to use during model training (MLflow, TensorBoard, etc.)
        self._list_trackers : list[str] = []


    @staticmethod
    @abstractmethod
    def load_from_file(model_path : str = None) -> PreTrainedModel:
        pass


    @abstractmethod
    def save(self):
        """Save the model to the local models directory.

        The model is saved with the Hugging Face "save_model" function and can
        be retrieved using the specified "model_name" from the local data storage.
        This method can be overridden to save additional model information (e.g., the TrajTokenizer instance used to process data).
        """
        if self._trainer is None :
            raise ValueError("Error : you must configure the Trainer of your model before saving it!")
        
        self._trainer.save_model(output_dir = self._model_path)


    @abstractmethod
    def _process_data(self):
        """Pre-process the Hugging Face dataset (e.g., truncation, padding, etc.) before model training.
        """
        pass

    
    @abstractmethod
    def config_training(self):
        """Configure the training parameters, call the "_process_data" method and create the Hugging Face Trainer instance for model training.
        """
        if self._model is None :
            raise ValueError("Error: The Model must be instantied before configuring your training!")
        
    
    @abstractmethod
    def config_mlflow(self):
        pass


    def train(self):
        """Train the model based on the specified tracking method (e.g., no tracking, MLflow, W&B, etc.).
        """
        if not torch.cuda.is_available() :
            raise Exception("Error : Cuda is not available!")

        if self._trainer is None :
            raise ValueError('Error : you must configure the training of your model!')
        
        # Specified tracking method
        trainer_report = self._trainer.args.report_to

        # MLflow tracking
        if "mlflow" in trainer_report:
            if self._mlflow_tracker is None :
                raise ValueError("Error : you must configure MLflow before training your model!")
            self._mlflow_tracker.train()

        # No tracking
        else:
            self._trainer.train()


    def get_model(self) :
        """Return the model architecture (Hugging Face PreTrainedModel instance).
        """
        if self._model is None :
            raise ValueError("Error : your model is not instantied!")
        
        return self._model