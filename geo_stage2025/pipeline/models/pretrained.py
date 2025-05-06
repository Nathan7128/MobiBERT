from abc import ABC, abstractmethod

from hf_datasets.datasets import HuggingFaceDataset
from traj_tokenizers.tokenizers import TrajTokenizer

from typing import Optional, Literal, List


class TrajModel(ABC):
    def __init__(self, training_dataset : HuggingFaceDataset, tokenizer : TrajTokenizer):
        self._training_dataset = training_dataset
        self._tokenizer = tokenizer
        self._model_config = None
        self._model_hp = ["num_attention_heads", "num_hidden_layers", "hidden_size", "intermediate_size"]
        self._model = None
    

    def configModel(self):
        pass


    def configMLflow(self):
        

    
    @abstractmethod
    def configTraining(self):
        pass


    def train(self):
        pass



class TrajDeberta(TrajModel) :
    def __init__(self, training_dataset, tokenizer):
        super().__init__(training_dataset, tokenizer)

    
    def configTraining(self, use_mlflow = True, mlm_probability = 0.15, nb_epochs = 2, batch_size = 32, metrics = list[TrajMetric]):
