"""
This Python module contains the implementations of the classes that represent Hugging Face models used for pre-training task.
These models are implemented to process trajectory data.
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

import sys
sys.path.append("geo_stage2025")

import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import json

from typing import Literal

from abc import abstractmethod

from transformers import (RobertaConfig, DebertaConfig, ModernBertConfig, RobertaForMaskedLM, DebertaForMaskedLM, ModernBertForMaskedLM,
                          DataCollatorForLanguageModeling, TrainingArguments, AutoModelForPreTraining)
from transformers.trainer import Trainer

# Internal libraries

from pipeline.utils import mlfow_data_path
from pipeline.hf_traj_datasets.datasets import HuggingFaceTrajDataset
from pipeline.traj_tokenizers.tokenizers import TrajTokenizer
from pipeline.models.traj_mlflow import MLflowTracker
from pipeline.models.utils import pretrained_models_path
from pipeline.models.traj_model import TrajModel

# --------------------------------------------------------- VARIABLE DEFINITIONS -----------------------------------------------------------------------------------------------------------------------

_model_checkpoints_path = os.path.join(pretrained_models_path, "checkpoints")

# --------------------------------------------------------- CLASS IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

class TrajPreTrainer(TrajModel):

    def __init__(self, model_name : str, dataset : HuggingFaceTrajDataset = None, tokenizer : TrajTokenizer = None):
        """Class that inherits from TrajModel and represents a Hugging Face pre-trainer model used for trajectory data processing.

        The pre-training technique used is the Masked Language Modeling, derived from self-supervised learning.  
        See the TrajModel documentation for additional information.  
        If a pre-trained model with the same name as "model_name" already exists in your local data, then
        the model will be automatically loaded, along with the tokenizer used to process data and the previous specified dataset.

        Args:
            model_name (str): Name used to store the model in the local library data storage
            dataset (HuggingFaceTrajDataset, optional): Dataset used to train the model. The input data should not be preprocessed (padded, truncated, etc.).
                In fact, the dataset should only include at least a "text" column containing the text sequences used to train the model. Defaults to None.
            tokenizer (TrajTokenizer, optional): Tokenizer used to process the data before it is used for model training. Defaults to None.
        """
        super().__init__(model_name = model_name, dataset = dataset, tokenizer = tokenizer)
        
        # Tokenizer used to preprocess the dataset
        self._tokenizer = tokenizer

        # Key model paremeters (only those configurable by the user)
        self._model_params : dict[str] = None

        # Path to the pre-trained model
        self._model_path = os.path.join(pretrained_models_path, model_name)
        # Path to the JSON file that contains additional information to be saved with the model
        self._model_info_path = os.path.join(self._model_path, "model_info.json")

        if os.path.exists(self._model_path):
            self._load_saved_model()
        elif dataset is None:
            raise ValueError("Error: you must specify a dataset to train your model!")
        elif tokenizer is None:
            raise ValueError("Error: you must specify a tokenizer to process your data!")
        
    
    @staticmethod
    def load_from_file(model_path = None):
        if not(os.path.exists(model_path)):
            raise FileExistsError("Error: No TrajModel is stored here!")
    
        extra_info_path = os.path.join(model_path, "extra_info.json")
        with open(extra_info_path, "r") as f:
            extra_info = json.load(f)

        model_classes = get_module_classes(sys.modules[__name__])
        model_class : type[TrajModel] = model_classes[extra_info["class"]]

        dataset = HuggingFaceTrajDataset.load_from_file(dataset_path = extra_info["dataset_path"])


    def _load_saved_model(self):
        self._model = AutoModelForPreTraining.from_pretrained(self._model_path)
        with open(self._model_info_path, mode = "r") as file:
            model_info = json.load(file)
        self._tokenizer = 
    
    def save(self):
        super().save()

        model_info = {
            "dataset_name" : self._dataset.get_name(),
            "tokenizer_name" : self._tokenizer.get_name(),
            "model_params" : self._model_params
        }

        with open(self._model_info_path, "w") as file:
            json.dump(obj = model_info, fp = self._model_info_path)


    @abstractmethod
    def config_model(self):
        """Configure model parameters (and hyperparameters) and create its architecture.
        """
        pass


    def config_mlflow(self, params_to_log : dict[str] = {}, track_loss = True, system_metrics = True):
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
        self._mlflow_tracker = MLflowTracker(trainer = self._trainer, params_to_log = params_to_log, tracking_metrics = [loss],
                                             system_metrics = system_metrics, tracking_name = self._name)
        self._mlflow_tracker.setup(experiment_name = "Pre-trained Models", tracking_data_path = mlfow_data_path)

        self._list_trackers.append("mlflow")
    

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



class DebertaTrajPreTrainer(TrajPreTrainer) :

    def __init__(self, model_name : str = None, dataset = None, tokenizer = None):
        """Class that inherits from TrajPreTrainer and represents a Hugging Face pre-trainer for Deberta model.

        See the TrajPreTrainer documentation for additional information.
        """
        super().__init__(model_name, dataset, tokenizer)

    
    def _process_data(self):
        self._processed_dataset = self._tokenizer.tokenize_dataset(dataset = self._dataset.get_hf_dataset())


    def config_model(self, num_attention_heads = 12, num_hidden_layers = 12, hidden_size = 768, intermediate_size = 3072) :
        # Create a dictionary containing the function's parameters
        model_params = locals().copy()
        model_params.pop("self")
        self._model_params = model_params

        # Get the attributes of the tokenizer
        tokenizer_vocab = self._tokenizer.get_tokenizer().get_vocab()
        special_tokens_map = self._tokenizer.get_tokenizer().special_tokens_map

        # Create a Hugging Face model configuration instance
        config = DebertaConfig(
            num_attention_heads = num_attention_heads,
            num_hidden_layers = num_hidden_layers,
            hidden_size = hidden_size,
            intermediate_size = intermediate_size,
            # Config the vocabulary of the model
            max_position_embeddings = self._tokenizer.get_sequence_max_length(),
            vocab_size = self._tokenizer.get_vocab_size(),
            pad_token_id = tokenizer_vocab[special_tokens_map["pad_token"]],
        )

        # Create the PreTrainedModel instance
        self._model = DebertaForMaskedLM(config = config)

    
    def config_training(self, mlm_probability = 0.15, nb_epochs = 2, batch_size = 32):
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
            report_to = self._list_trackers,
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
        """Class that inherits from TrajPreTrainer and represents a Hugging Face pre-trainer for Roberta model.

        See the TrajPreTrainer documentation for additional information.
        """
        super().__init__(model_name, dataset, tokenizer)

    
    def _process_data(self):
        self._processed_dataset = self._tokenizer.tokenize_dataset(dataset = self._dataset.get_hf_dataset())


    def config_model(self, num_attention_heads = 12, num_hidden_layers = 12, hidden_size = 768, intermediate_size = 3072) :
        # Create a dictionary containing the function's parameters
        model_params = locals().copy()
        model_params.pop("self")
        self._model_params = model_params

        # Get the attributes of the tokenizer
        tokenizer_vocab = self._tokenizer.get_tokenizer().get_vocab()
        special_tokens_map = self._tokenizer.get_tokenizer().special_tokens_map

        # Create a Hugging Face model configuration instance
        config = RobertaConfig(
            num_attention_heads = num_attention_heads,
            num_hidden_layers = num_hidden_layers,
            hidden_size = hidden_size,
            intermediate_size = intermediate_size,
            # Config the vocabulary of the model
            max_position_embeddings = self._tokenizer.get_sequence_max_length(),
            vocab_size = self._tokenizer.get_vocab_size(),
            bos_token_id = tokenizer_vocab[special_tokens_map["bos_token"]],
            eos_token_id = tokenizer_vocab[special_tokens_map["eos_token"]],
            pad_token_id = tokenizer_vocab[special_tokens_map["pad_token"]],
        )
        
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
        


class ModernBertTrajPreTrainer(TrajPreTrainer) :

    def __init__(self, model_name : str = None, dataset = None, tokenizer = None):
        """Class that inherits from TrajPreTrainer and represents a Hugging Face pre-trainer for ModernBert model.

        See the TrajPreTrainer documentation for additional information.
        """
        super().__init__(model_name, dataset, tokenizer)
    

    def _process_data(self):
        self._processed_dataset = self._tokenizer.tokenize_dataset(dataset = self._dataset.get_hf_dataset())

    
    def config_model(self, num_attention_heads = 12, num_hidden_layers = 22, hidden_size = 768, intermediate_size = 1152):
        # Create a dictionary containing the function's parameters
        model_params = locals().copy()
        model_params.pop("self")
        self._model_params = model_params

        # Get the attributes of the tokenizer
        tokenizer_vocab = self._tokenizer.get_tokenizer().get_vocab()
        special_tokens_map = self._tokenizer.get_tokenizer().special_tokens_map

        # Create a Hugging Face model configuration instance
        config = ModernBertConfig(
            num_attention_heads = num_attention_heads,
            num_hidden_layers = num_hidden_layers,
            hidden_size = hidden_size,
            intermediate_size = intermediate_size,
            # Config the vocabulary of the model
            max_position_embeddings = self._tokenizer.get_sequence_max_length(),
            vocab_size = self._tokenizer.get_vocab_size(),
            bos_token_id = tokenizer_vocab[special_tokens_map["bos_token"]],
            cls_token_id = tokenizer_vocab[special_tokens_map["cls_token"]],
            eos_token_id = tokenizer_vocab[special_tokens_map["eos_token"]],
            pad_token_id = tokenizer_vocab[special_tokens_map["pad_token"]],
            sep_token_id = tokenizer_vocab[special_tokens_map["sep_token"]],
        )
        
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