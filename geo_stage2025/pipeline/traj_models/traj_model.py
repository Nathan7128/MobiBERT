"""
This Python module contains the implementation of the base class that represents a Hugging Face dataset used to process trajectory data.
This class serves as a template for all other classes of our library that represent more specific Hugging Face models
(Roberta for pre-training task, Deberta for fine-tuning, etc.).
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

from abc import ABC, abstractmethod
from typing import Literal
import os

from datasets import Dataset
from transformers import PreTrainedModel
from transformers.trainer import Trainer
import torch

# Internal libraries

from pipeline.hf_traj_datasets.datasets import HuggingFaceTrajDataset
from pipeline.traj_tokenizers.tokenizers import TrajTokenizer
from pipeline.traj_models.traj_mlflow import MLflowTracker

# --------------------------------------------------------- CLASS IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

class TrajModel(ABC):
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

    def __init__(self, model_name : str, dataset : HuggingFaceTrajDataset = None):
        # Name of the model used to store it in the models folder
        self._name = model_name
        # Directory containing the data related to this TrajModel
        self._model_dir : str = None
        # Path to the Hugging Face model
        self._hf_model_path : str = None
        # Path to the JSON file containing additional information about the TrajModel instance
        self._extra_info_path : str = None

        # Model architecture
        self._model : PreTrainedModel = None
        # Key model parameters (only those configurable by the user)
        self._model_params : dict[str] = None
        # Hugging Face Trainer used for model training and saving
        self._trainer : Trainer = None
        # Boolean indicating whether the TrajModel has been trained or not
        self._is_trained = False

        # "Raw" HuggingFaceTrajDataset used to train the model
        self._dataset = dataset
        # Preprocessed Hugging Face dataset, ready to be used by the model
        self._preprocessed_dataset : Dataset = None
        
        # Tokenizer used to preprocess the dataset
        self._tokenizer : TrajTokenizer = None

        # MLflowTracker instance, used to track model training
        self._mlflow_tracker : MLflowTracker = None
        # List containing all the model training Tracker configured
        self._list_trackers : list[str] = []


    @staticmethod
    @abstractmethod
    def load_from_file(model_dir : str = None) -> PreTrainedModel:
        pass


    @abstractmethod
    def save(self):
        """Save the model to the local models directory.

        The model is saved with the Hugging Face "save_model" function and can
        be retrieved using the specified "model_name" from the local data storage.
        This method can be overridden to save additional model information (e.g., the TrajTokenizer instance used to preprocess data).
        """
        if not(self._is_trained):
            raise ValueError("Error: You must train your model (using the train method) before saving it!")
        if os.path.exists(self._model_dir):
            raise FileExistsError(f"""Error: this TrajModel already exists: {self._model_dir}!
                                  Please delete it from your files or load it using TrajModel.load_from_file method.""")
        if not(os.path.exists(self._tokenizer.get_dir())):
            print("Caution: The TrajTokenizer associated with this TrajModel is not saved in your local data.\n"
                  "Saving it now...")
            self._tokenizer.save()
        
        self._model.save_pretrained(save_directory = self._hf_model_path)


    @abstractmethod
    def preprocess_data(self):
        """Preprocess the Hugging Face dataset (e.g., truncation, padding, etc.) before model training.
        """
        if self._preprocessed_dataset is not None:
            raise ValueError("Error: The dataset is already preprocessed!")
        if self._tokenizer is None:
            raise ValueError("Error: There is no TrajTokenizer associated with this TrajModel!\n"
                             "Please use the set_tokenizer method.")
        if self._dataset is None:
            raise ValueError("Error: There is no HuggingFaceTrajDataset associated with this TrajModel!\n"
                             "Please use the set_dataset method.")

    
    @abstractmethod
    def config_model(self):
        if self._model is not None:
            raise ValueError("Error: The Hugging Face model associated with this TrajModel is already configured!")


    @abstractmethod
    def config_training(self):
        """Configure the training parameters, automatically preprocess the dataset (preprocess_data method)
        and create the Hugging Face Trainer instance for model training.
        """
        if self._trainer is not None:
            raise ValueError("Error: The training of the Hugging Face model associated with this TrajModel is already configured!")
        if self._model is None :
            raise ValueError("Error: The Model must be instantied before configuring your training!\n"
                             "Please use the config_model method.")
        
        # Preprocess the dataset before passing it to the model Trainer
        if self._preprocessed_dataset is None:
            self.preprocess_data()
        
    
    @abstractmethod
    def config_mlflow(self):
        if self._mlflow_tracker is not None:
            raise ValueError("Error: The MLflow Tracker associated with this TrajModel is already configured!")
        if self._trainer is None :
            raise ValueError("Error: You must configure the training of your model before configuring MLflow!\n"
                             "Please use the config_training method.")


    def train(self):
        """Train the model based on the specified tracking method (e.g., no tracking, MLflow, W&B, etc.).
        """
        if self._is_trained:
            raise ValueError("Error: The Hugging Face model associated with this TrajModel has already been trained!")
        if not torch.cuda.is_available() :
            raise Exception("Error: Cuda is not available!")
        if self._trainer is None :
            raise ValueError("Error: You must configure the training of your model!\n"
                             "Please use the config_training method.")

        # MLflow tracking
        if "mlflow" in self._list_trackers:
            self._mlflow_tracker.train()

        # No tracking
        else:
            self._trainer.train()

        self._is_trained = True
        self._model = self._trainer.model


    def get_name(self):
        """Return the name of the TrajModel instance.
        """
        return self._name
    

    def get_dir(self):
        """_summary_
        """
        return self._model_dir
    

    def get_traj_tokenizer(self):
        """_summary_
        """
        if self._tokenizer is None:
            raise ValueError("Error: There is no TrajTokenizer associated with this TrajModel!\n"
                             "Please use the set_tokenizer method.")
        return self._tokenizer


    def get_model(self) :
        """Return the Hugging Face model.
        """
        if self._model is None :
            raise ValueError("Error: The Hugging Face model associated with this TrajModel is not configured!\n"
                             "Please use the config_model method.")
        return self._model
    

    def get_model_params(self, choice : Literal["Configured", "All"] = "Configured") :
        """Return a dictionary with either the configured model parameters or all avalaible model parameters.

        Args:
            choice (str, optional): If "Configured", returns only the parameters of the
                model specified within the `config_model` function.  
                If "All" is specified, returns all available model parameters
                using the Hugging Face PreTrainedModel's `config` attribute.  
                Defaults to "Configured".
        """
        if self._model_params is None :
            raise ValueError("Error: your model is not configured!")
        
        if choice == "Configured":
            return self._model_params
        
        elif choice == "All":
            return self._model.config
        

    def set_dataset(self, dataset : HuggingFaceTrajDataset):
        self._dataset = dataset

    def set_tokenizer(self, tokenizer : TrajTokenizer):
        self._tokenizer = tokenizer