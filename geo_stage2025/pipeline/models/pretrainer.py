"""

"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

from abc import ABC, abstractmethod

import sys
sys.path.append("geo_stage2025")

import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch

from typing import Literal

from transformers import (RobertaConfig, DebertaConfig, ModernBertConfig, RobertaForMaskedLM, DebertaForMaskedLM, ModernBertForMaskedLM,
                          PreTrainedModel, DataCollatorForLanguageModeling, TrainingArguments)
from transformers.trainer import Trainer

from datasets import Dataset

# Internal libraries

from pipeline.utils import mlfow_data_path
from pipeline.hf_datasets.datasets import HuggingFaceDataset
from pipeline.traj_tokenizers.tokenizers import TrajTokenizer
from pipeline.models.traj_mlflow import MLflowTracker
from pipeline.models.utils import pretrained_models_path

# --------------------------------------------------------- VARIABLE DEFINITIONS -----------------------------------------------------------------------------------------------------------------------

_model_checkpoints_path = os.path.join(pretrained_models_path, "checkpoints")

# --------------------------------------------------------- CLASS IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

class TrajPreTrainer(ABC):

    def __init__(self, model_name : str, dataset : HuggingFaceDataset, tokenizer : TrajTokenizer):
        """Class that modelize a Hugging Face pre-trainer model used for trajectory data processing.

        The pre-training technic used is the Masked Langage Modeling, issu from self-supervised learning.  
        This class allows to implement several various model architectures with different hyperparameters (e.g., Roberta, Deberta, etc.).  
        The models can be saved and retrieved (after be trained) in the library data storage thanks to its "model_name".  
        Before training your model, you should configure its architecture using "config_model" method
        and its training using "config_training".  
        Optionally, you can also configure a tracker UI for your model training, such as MLflow ("config_mlflow" method).

        Args:
            model_name (str): Name used to store the model in the local library data storage
            dataset (HuggingFaceDataset): Dataset used to train the model. The input data should not be processed (padded, truncated, etc.).
                In fact, the dataset should only include at least a "text" column containing the text sequences used to train the model.
            tokenizer (TrajTokenizer): Tokenizer used to process the data before used them for model training.
        """
        # Name of the model used to store it in the pre-trained models folder.
        self._name = model_name
        # Path to the pre-trained models directory
        self._model_path = os.path.join(pretrained_models_path, model_name)

        # "Raw" Hugging Face dataset used to train the model
        self._dataset = dataset.get_hf_dataset()
        # Processed Hugging Face dataset, ready to be used by the model
        self._processed_dataset : Dataset = None
        # Tokenizer used to preprocess the dataset
        self._tokenizer = tokenizer

        # Key model paremeters (only those configurable by the user)
        self._model_params : dict[str] = None
        # Model architecture
        self._model : PreTrainedModel = None
        # Hugging Face Trainer used for model training and saving
        self._trainer : Trainer = None

        # MLflowTracker instance, used to track model training
        self._mlflow_tracker : MLflowTracker = None


    @abstractmethod
    def _process_data(self):
        """Pre-process the Hugging Face dataset (e.g., truncation, padding, etc.) before model training.
        """
        pass
    

    @abstractmethod
    def config_model(self):
        """Configure model parameters (and hyperparameters) and create its architecture.
        """
        pass

    
    @abstractmethod
    def config_training(self):
        """Configure the training parameters, call the "_process_data" method and create the Hugging Face Trainer instance for model training.
        """
        if self._model is None :
            raise ValueError("Error: The Model must be instantied before configuring your training!")


    def config_mlflow(self, params_to_log : dict[str] = None, track_loss = True, system_metrics = True):
        """Configure and create an MLflow tracker to be used during model training.

        Args:
            params_to_log (dict[str], optional): Dictionnary of parameters (e.g., model hyperparameters) to be visualized in the MLflow UI.
                Please call the "get_model_params" method to view the model parameters. Defaults to None.
            track_loss (bool, optional): Whether to track the loss during  model training. Defaults to True.
            system_metrics (bool, optional): Whether to track system performance (e.g., CPU, GPU, memory, etc.)
                during model training. Defaults to True.
        """
        if self._trainer is None :
            raise ValueError('Error : you must configure the training of your model ("config_training" method) before configuring MLflow.')

        loss = "loss" if track_loss else None

        # Create and set up the MLflowTracker instance with the configuration specified by the user
        self._mlflow_tracker = MLflowTracker(trainer = self._trainer, params_to_log = params_to_log, tracking_metrics = loss,
                                             system_metrics = system_metrics, tracking_name = self._name)
        self._mlflow_tracker.setup(experiment_name = "Pre-trained Models", tracking_data_path = mlfow_data_path)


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


    def save(self):
        """Save the model to the local pre-trained models directory.

        The model is saved with the Hugging Face "save_model" function and can
        be retrieved using the specified "model_name" from the local data storage.
        """
        if self._trainer is None :
            raise ValueError("Error : you must configure the Trainer of your model before saving it!")
        
        self._trainer.save_model(output_dir = self._model_path)
    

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
            raise ValueError("Error : your model is not configured!")
        
        if choice == "Configured":
            return self._model_params
        
        elif choice == "All":
            return self._model.config


    def get_model(self) :
        """Return the model architecture (Hugging Face PreTrainedModel instance).
        """
        if self._model_params is None :
            raise ValueError("Error : your model is not configured!")
        
        return self._model



class DebertaTrajPreTrainer(TrajPreTrainer) :
    def __init__(self, model_name : str = None, dataset = None, tokenizer = None):
        super().__init__(model_name, dataset, tokenizer)

    
    def _process_data(self):
        self._processed_dataset = self._tokenizer.tokenize_dataset(dataset = self._dataset)


    def config_model(self, num_attention_heads = 12, num_hidden_layers = 12, hidden_size = 768, intermediate_size = 3072) :
        # Create a dictionary containing the function's parameters
        model_params = locals().copy()
        model_params.pop("self")
        self._model_params = model_params

        # Create a Hugging Face model configuration instance
        config = DebertaConfig(
            max_position_embeddings = self._tokenizer.get_sequence_max_length(),
            vocab_size = self._tokenizer.get_vocab_size(),
            num_attention_heads = num_attention_heads,
            num_hidden_layers = num_hidden_layers,
            hidden_size = hidden_size,
            intermediate_size = intermediate_size,
        )
        # Set the vocabulary size based on the tokenizer
        config.vocab_size = len(self._tokenizer.get_tokenizer().get_vocab())
        # Create the PreTrainedModel instance
        self._model = DebertaForMaskedLM(config = config)

    
    def config_training(self, use_mlflow = True, mlm_probability = 0.15, nb_epochs = 2, batch_size = 32):
        super().config_training()

        # Data Collator instance for Masked Language Modeling
        data_collator = DataCollatorForLanguageModeling(tokenizer = self._tokenizer.get_tokenizer(), mlm = True,
                                                        mlm_probability = mlm_probability)
        
        # Configure the traning arguments used to create the Trainer instance
        training_args = TrainingArguments(
            output_dir = os.path.join(_model_checkpoints_path, self._name),
            overwrite_output_dir = True,
            num_train_epochs = nb_epochs,
            per_device_eval_batch_size = batch_size,
            save_steps = 2000,
            save_total_limit = 20,
            prediction_loss_only = True,
            report_to = "mlflow" if use_mlflow else None,
        )

        # Preprocess the dataset before passing it to the model Trainer
        self._process_data()

        # Create the model Trainer instance
        self._trainer = Trainer(model = self._model,
                                args = training_args,
                                data_collator = data_collator,
                                train_dataset = self._processed_dataset)



class RobertaTrajPreTrainer(TrajPreTrainer) :
    def __init__(self, model_name : str = None, dataset = None, tokenizer = None):
        super().__init__(model_name, dataset, tokenizer)

    
    def _process_data(self):
        self._processed_dataset = self._tokenizer.tokenize_dataset(dataset = self._dataset)


    def config_model(self, num_attention_heads = 12, num_hidden_layers = 12, hidden_size = 768, intermediate_size = 3072) :
        # Create a dictionary containing the function's parameters
        model_params = locals().copy()
        model_params.pop("self")
        self._model_params = model_params

        # Create a Hugging Face model configuration instance
        config = RobertaConfig(
            max_position_embeddings = self._tokenizer.get_sequence_max_length(),
            vocab_size = self._tokenizer.get_vocab_size(),
            num_attention_heads = num_attention_heads,
            num_hidden_layers = num_hidden_layers,
            hidden_size = hidden_size,
            intermediate_size = intermediate_size,
        )
        # Set the vocabulary size based on the tokenizer
        config.vocab_size = len(self._tokenizer.get_tokenizer().get_vocab())
        # Create the PreTrainedModel instance
        self._model = RobertaForMaskedLM(config = config)

    
    def config_training(self, use_mlflow = True, mlm_probability = 0.15, nb_epochs = 2, batch_size = 32):
        super().config_training()

        # Data Collator instance for Masked Language Modeling
        data_collator = DataCollatorForLanguageModeling(tokenizer = self._tokenizer.get_tokenizer(), mlm = True,
                                                        mlm_probability = mlm_probability)
        
        # Configure the traning arguments used to create the Trainer instance
        training_args = TrainingArguments(
            output_dir = os.path.join(_model_checkpoints_path, self._name),
            overwrite_output_dir = True,
            num_train_epochs = nb_epochs,
            per_device_eval_batch_size = batch_size,
            save_steps = 2000,
            save_total_limit = 20,
            prediction_loss_only = True,
            fp16 = True,
            report_to = "mlflow" if use_mlflow else None,
        )

        # Preprocess the dataset before passing it to the model Trainer
        self._process_data()

        # Create the model Trainer instance
        self._trainer = Trainer(model = self._model,
                                args = training_args,
                                data_collator = data_collator,
                                train_dataset = self._processed_dataset)
        


class ModernBERTTrajPreTrainer(TrajPreTrainer) :
    def __init__(self, model_name : str = None, dataset = None, tokenizer = None):
        super().__init__(model_name, dataset, tokenizer)
    

    def _process_data(self):
        self._processed_dataset = self._tokenizer.tokenize_dataset(dataset = self._dataset)

    
    def config_model(self, num_attention_heads = 12, num_hidden_layers = 22, hidden_size = 768, intermediate_size = 1152):
        # Create a dictionary containing the function's parameters
        model_params = locals().copy()
        model_params.pop("self")
        self._model_params = model_params

        # Create a Hugging Face model configuration instance
        config = ModernBertConfig(
            max_position_embeddings = self._tokenizer.get_sequence_max_length(),
            vocab_size = self._tokenizer.get_vocab_size(),
            num_attention_heads = num_attention_heads,
            num_hidden_layers = num_hidden_layers,
            hidden_size = hidden_size,
            intermediate_size = intermediate_size,
        )
        # Set the vocabulary size based on the tokenizer
        config.vocab_size = len(self._tokenizer.get_tokenizer().get_vocab())
        # Create the PreTrainedModel instance
        self._model = ModernBertForMaskedLM(config = config)


    def config_training(self, use_mlflow = True, mlm_probability = 0.30, nb_epochs = 2, batch_size = 32):
        super().config_training()

        # Data Collator instance for Masked Language Modeling
        data_collator = DataCollatorForLanguageModeling(tokenizer = self._tokenizer.get_tokenizer(), mlm = True,
                                                        mlm_probability = mlm_probability)
        
        # Configure the traning arguments used to create the Trainer instance
        training_args = TrainingArguments(
            output_dir = os.path.join(_model_checkpoints_path, self._name),
            overwrite_output_dir = True,
            num_train_epochs = nb_epochs,
            per_device_eval_batch_size = batch_size,
            save_steps = 2000,
            save_total_limit = 20,
            prediction_loss_only = True,
            report_to = "mlflow" if use_mlflow else None,
        )

        # Preprocess the dataset before passing it to the model Trainer
        self._process_data()

        # Create the model Trainer instance
        self._trainer = Trainer(model = self._model,
                                args = training_args,
                                data_collator = data_collator,
                                train_dataset = self._processed_dataset)