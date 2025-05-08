from abc import ABC, abstractmethod

from hf_datasets.datasets import HuggingFaceDataset
from traj_tokenizers.tokenizers import TrajTokenizer
from traj_mlflow import MLflowTracker, CustomMLflowCallbacks

from transformers import RobertaConfig, DebertaConfig, DebertaForMaskedLM, PreTrainedModel
from transformers.trainer import Trainer
from transformers.integrations.integration_utils import MLflowCallback

mlflow_evaluation_metrics = ["train_runtime", "epoch_runtime"]
"""List of metrics to log with MLflow after training."""



class TrajModel(ABC):
    def __init__(self, model_name : str = None, training_dataset : HuggingFaceDataset = None, tokenizer : TrajTokenizer = None):
        self._name = model_name
        self._training_dataset = training_dataset
        self._tokenizer = tokenizer
        self._model_params : dict[str] = None
        self._model : PreTrainedModel = None
        self._trainer : Trainer = None
        self._mlflow_tracker : MLflowTracker = None
    

    def configModel(self):
        pass

    
    @abstractmethod
    def configTraining(self):
        pass


    def configMLflow(self, exclude_params : list[str] = None, track_loss = True, system_metrics = True,
                     evaluation_metrics : list[str] = None):
        if self._trainer is None :
            raise ValueError('Error : you must configure the training of your model ("configTraining" method) before configuring MLflow.')

        for params in exclude_params :
            if params not in self._model_params :
                raise ValueError(f"Error : {params} is not included in the model's parameters : {list(self._model_params.keys())}")
            
        for evaluation_metric in evaluation_metrics:
            if evaluation_metric not in mlflow_evaluation_metrics :
                raise ValueError(f"Error : {evaluation_metric} is not among the available evaluation metrics : {mlflow_evaluation_metrics}")
            
        mlflow_model_params = [param for param in self._model_params if param not in exclude_params]
            
        loss = "loss" if track_loss else None

        mlflow_callback = CustomMLflowCallbacks(model_params = mlflow_model_params, tracking_metrics = loss)

        self._trainer.remove_callback(MLflowCallback)
        self._trainer.add_callback(mlflow_callback)

        self._mlflow_tracker = MLflowTracker(system_metrics = system_metrics, evaluation_metrics = evaluation_metrics, tracking_name = self._name)


    def train(self):
        pass
    

    def getModelParams(self) :
        return self._model_params


    def getModel(self) :
        return self._model



class TrajDeberta(TrajModel) :
    def __init__(self, training_dataset, tokenizer):
        super().__init__(training_dataset, tokenizer)


    def configModel(self, vocab_size = 52000, max_position_embeddings = 516, num_attention_heads = 12, num_hidden_layers = 12, hidden_size = 768) :
        model_params = locals().copy()
        model_params.pop("self")
        self._model_params = model_params

        config = DebertaConfig(**model_params)
        self._model = DebertaForMaskedLM(config = config)

    
    def configTraining(self, use_mlflow = True, mlm_probability = 0.15, nb_epochs = 2, batch_size = 32, metrics = list[TrajMetric]):
