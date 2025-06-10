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
from abc import abstractmethod

from transformers import (RobertaConfig, DebertaConfig, ModernBertConfig, RobertaForMaskedLM, DebertaForMaskedLM, ModernBertForMaskedLM,
                          DataCollatorForLanguageModeling, TrainingArguments, AutoModelForPreTraining)
from transformers.trainer import Trainer

# Internal libraries

from pipeline import hf_traj_datasets, traj_tokenizers
from pipeline.utils import mlflow_data_dir, get_module_classes
from pipeline.hf_traj_datasets.datasets import HuggingFaceTrajDataset
from pipeline.traj_tokenizers.tokenizers import TrajTokenizer
from pipeline.traj_models.traj_mlflow import MLflowTracker
from pipeline.traj_models.utils import pre_trained_models_dir, hf_model_dirname, extra_info_filename
from pipeline.traj_models.traj_model import TrajModel

# --------------------------------------------------------- VARIABLE DEFINITIONS -----------------------------------------------------------------------------------------------------------------------

_model_checkpoints_dir = os.path.join(pre_trained_models_dir, "checkpoints")
"""Directory containing the model checkpoint data."""

# --------------------------------------------------------- CLASS IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

class TrajPreTrainedModel(TrajModel):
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

    def __init__(self, model_name : str, dataset : HuggingFaceTrajDataset = None, tokenizer : TrajTokenizer = None):
        super().__init__(model_name = model_name, dataset = dataset)

        # Directory containing the data related to this TrajPreTrainedModel
        self._model_dir = os.path.join(pre_trained_models_dir, model_name)
        # Path to the Hugging Face PreTrained model
        self._hf_model_path : str = os.path.join(self._model_dir, hf_model_dirname)
        # Path to the JSON file containing additional information about the TrajPreTrainedModel instance
        self._extra_info_path = os.path.join(self._model_dir, extra_info_filename)

        # Key model parameters (only those configurable by the user)
        self._model_params : dict[str] = None
        
        # Tokenizer used to preprocess the dataset
        self._tokenizer = tokenizer

        
    @staticmethod
    def load_from_file(model_dir):
        if not(os.path.exists(model_dir)):
            raise FileNotFoundError("Error: No TrajPreTrainedModel is stored here!")
    
        extra_info_path = os.path.join(model_dir, extra_info_filename)
        with open(extra_info_path, "r") as f:
            extra_info = json.load(f)

        model_classes = get_module_classes(sys.modules[__name__])
        model_class : type[TrajPreTrainedModel] = model_classes[extra_info["class"]]

        dataset_dir = extra_info["dataset_dir"]
        if os.path.exists(dataset_dir):
            dataset = HuggingFaceTrajDataset.load_from_file(dataset_dir = dataset_dir)
        else :
            dataset_name = extra_info["dataset_name"]
            dataset_classes = get_module_classes(hf_traj_datasets)
            dataset_class : type[HuggingFaceTrajDataset] = dataset_classes[extra_info["dataset_class"]]
            dataset = dataset_class(dataset_name = dataset_name)

        tokenizer_dir = extra_info["tokenizer_dir"]
        if os.path.exists(tokenizer_dir):
            tokenizer = TrajTokenizer.load_from_file(tokenizer_dir = tokenizer_dir)
        else :
            tokenizer_name = extra_info["tokenizer_name"]
            tokenizer_classes = get_module_classes(traj_tokenizers)
            tokenizer_class : type[TrajTokenizer] = tokenizer_classes[extra_info["tokenizer_class"]]
            tokenizer = tokenizer_class(tokenizer_name = tokenizer_name)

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
            "tokenizer_dir" : self._tokenizer.get_dir(),
            "tokenizer_name" : self._tokenizer.get_name(),
            "tokenizer_class" : self._tokenizer.__class__.__name__,
        }

        with open(self._extra_info_path, "w") as file:
            json.dump(obj = model_info, fp = self._extra_info_path)


    @abstractmethod
    def config_model(self):
        """Configure model parameters (and hyperparameters) and create its architecture.
        """
        if self._model is not None:
            raise ValueError("Error: The Hugging Face model associated with this TrajModel is already configured!")


    def config_mlflow(self, params_to_log : dict[str] = {}, track_loss = True, system_metrics = True):
        """Configure and create an MLflow tracker to be used during model training.

        Args:
            params_to_log (dict[str], optional): Dictionnary of parameters (e.g., model hyperparameters) to be visualized in the MLflow UI.
                Please call the "get_model_params" method to view the model parameters. Defaults to None.
            track_loss (bool, optional): Whether to track the loss during  model training. Defaults to True.
            system_metrics (bool, optional): Whether to track system performance (e.g., CPU, GPU, memory, etc.)
                during model training. Defaults to True.
        """
        super().config_mlflow()

        loss = "loss" if track_loss else None

        # Create and set up the MLflowTracker instance with the configuration specified by the user
        self._mlflow_tracker = MLflowTracker(trainer = self._trainer, params_to_log = params_to_log, tracking_metrics = [loss],
                                             system_metrics = system_metrics, tracking_name = self._name)
        self._mlflow_tracker.setup(experiment_name = "Pre-trained Models", tracking_data_path = mlflow_data_dir)

        self._list_trackers.append("mlflow")



class DebertaTrajPreTrained(TrajPreTrainedModel) :
    """Class that inherits from TrajPreTrainedModel and represents a Hugging Face pre-trainer for Deberta model.

    See the TrajPreTrainedModel documentation for additional information.

    Args:
        model_name (str, optional): _description_. Defaults to None.
        dataset (_type_, optional): _description_. Defaults to None.
        tokenizer (_type_, optional): _description_. Defaults to None.
    """

    def __init__(self, model_name : str = None, dataset = None, tokenizer = None):
        super().__init__(model_name, dataset, tokenizer)

    
    def _process_data(self):
        super()._process_data()

        self._processed_dataset = self._tokenizer.tokenize_dataset(dataset = self._dataset.get_hf_dataset())


    def config_model(self, num_attention_heads = 12, num_hidden_layers = 12, hidden_size = 768, intermediate_size = 3072) :
        super().config_model()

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
            output_dir = os.path.join(_model_checkpoints_dir, self._name),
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



class RobertaTrajPreTrained(TrajPreTrainedModel) :
    """Class that inherits from TrajPreTrainedModel and represents a Hugging Face pre-trainer for Roberta model.

    See the TrajPreTrainedModel documentation for additional information.

    Args:
        model_name (str, optional): _description_. Defaults to None.
        dataset (_type_, optional): _description_. Defaults to None.
        tokenizer (_type_, optional): _description_. Defaults to None.
    """

    def __init__(self, model_name : str = None, dataset = None, tokenizer = None):
        super().__init__(model_name, dataset, tokenizer)

    
    def _process_data(self):
        super()._process_data()

        self._processed_dataset = self._tokenizer.tokenize_dataset(dataset = self._dataset.get_hf_dataset())


    def config_model(self, num_attention_heads = 12, num_hidden_layers = 12, hidden_size = 768, intermediate_size = 3072) :
        super().config_model()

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
            output_dir = os.path.join(_model_checkpoints_dir, self._name),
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
        


class ModernBertTrajPreTrainer(TrajPreTrainedModel) :

    def __init__(self, model_name : str = None, dataset = None, tokenizer = None):
        """Class that inherits from TrajPreTrainedModel and represents a Hugging Face pre-trainer for ModernBert model.

        See the TrajPreTrainedModel documentation for additional information.
        """
        super().__init__(model_name, dataset, tokenizer)
    

    def _process_data(self):
        super()._process_data()

        self._processed_dataset = self._tokenizer.tokenize_dataset(dataset = self._dataset.get_hf_dataset())

    
    def config_model(self, num_attention_heads = 12, num_hidden_layers = 22, hidden_size = 768, intermediate_size = 1152):
        super().config_model()
        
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
            output_dir = os.path.join(_model_checkpoints_dir, self._name),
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