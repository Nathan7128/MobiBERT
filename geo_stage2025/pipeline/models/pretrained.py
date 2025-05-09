from abc import ABC, abstractmethod

import os

from transformers import (RobertaConfig, DebertaConfig, DebertaForMaskedLM, PreTrainedModel, DataCollatorForLanguageModeling,
                          TrainingArguments)
from transformers.trainer import Trainer


from hf_datasets.datasets import HuggingFaceDataset
from traj_tokenizers.tokenizers import TrajTokenizer
from traj_mlflow import MLflowTracker
from traj_metrics import TrajMetric
from utils import models_path, model_checkpoints_path, tokenize_dataset



class TrajModel(ABC):
    def __init__(self, model_name : str = None, training_dataset : HuggingFaceDataset = None, tokenizer : TrajTokenizer = None):
        self._name = model_name
        self._training_dataset = training_dataset.get_hf_dataset()
        self._processed_training_dataset = None
        self._tokenizer = tokenizer.get_tokenizer()
        self._model_params : dict[str] = None
        self._model : PreTrainedModel = None
        self._trainer : Trainer = None
        self._mlflow_tracker : MLflowTracker = None

        self._model_path = os.path.join(models_path, "pretrained_models", model_name)
    

    def config_model(self):
        pass

    
    @abstractmethod
    def config_training(self):
        pass


    def config_mlflow(self, exclude_params : list[str] = None, track_loss = True, system_metrics = True):
        if self._trainer is None :
            raise ValueError('Error : you must configure the training of your model ("config_training" method) before configuring MLflow.')

        for params in exclude_params :
            if params not in self._model_params :
                raise ValueError(f"Error : {params} is not included in the model's parameters : {list(self._model_params.keys())}")
            
        mlflow_model_params = [param for param in self._model_params if param not in exclude_params]
            
        loss = "loss" if track_loss else None

        self._mlflow_tracker = MLflowTracker(trainer = self._trainer, model_params = mlflow_model_params, tracking_metrics = loss,
                                             system_metrics = system_metrics, tracking_name = self._name)
        
        current_file = os.path.dirname(__file__)
        mlflow_path = os.path.join(os.path.dirname(current_file), "data", "mlflow_data")
        
        self._mlflow_tracker.setup(experiment_name = "Pre-trained Models", tracking_data_path = mlflow_path, port = "8080")


    def train(self):
        pass
    

    def get_model_params(self) :
        return self._model_params


    def get_model(self) :
        return self._model



class TrajDeberta(TrajModel) :
    def __init__(self, training_dataset, tokenizer):
        super().__init__(training_dataset, tokenizer)


    def config_model(self, max_position_embeddings = 516, num_attention_heads = 12, num_hidden_layers = 12, hidden_size = 768) :
        model_params = locals().copy()
        model_params.pop("self")
        self._model_params = model_params

        config = DebertaConfig(**model_params)
        config.vocab_size = len(self._tokenizer.get_vocab())
        self._model = DebertaForMaskedLM(config = config)

    
    def config_training(self, use_mlflow = True, mlm_probability = 0.15, nb_epochs = 2, batch_size = 32, metrics = list[TrajMetric]):
        data_collator = DataCollatorForLanguageModeling(tokenizer = self._tokenizer, mlm = True,
                                                        mlm_probability = mlm_probability)
        
        training_args = TrainingArguments(
            output_dir = model_checkpoints_path,
            overwrite_output_dir = True,
            num_train_epochs = nb_epochs,
            per_device_eval_batch_size = batch_size,
            save_steps = 2000,
            save_total_limit = 20,
            prediction_loss_only = True,
            report_to = "mlflow" if use_mlflow else None,
        )

        self._trainer = Trainer(model = self._model,
                                args = training_args,
                                data_collator = data_collator,
                                train_dataset = tokenize_dataset(self._training_dataset))