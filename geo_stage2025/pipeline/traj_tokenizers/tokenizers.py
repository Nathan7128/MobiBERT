import sys
sys.path.append("geo_stage2025")

import os

from pipeline.hf_datasets.datasets import HuggingFaceDataset, GeolifeHFDataset, GowallaHFDataset

from abc import ABC, abstractmethod

from tokenizers import ByteLevelBPETokenizer

from transformers import AutoTokenizer

class TrajTokenizer(ABC) :
    def __init__(self, tokenizer_name : str, hf_dataset : HuggingFaceDataset):
        self._tokenizer = None
        self._tokenizer_model = None

        dataset_path = os.path.dirname(hf_dataset.get_dataset_path())
        self._tokenizer_path = os.path.join(dataset_path, tokenizer_name)
        self._dataset = hf_dataset.get_hf_dataset()

        if os.path.exists(self._tokenizer_path) :
            # Load the saved tokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self._tokenizer_path)


    @abstractmethod
    def _initialize(self) :
        pass


    def get_tokenizer(self) :
        """Return the pretrained tokenizer.
        """
        if self._tokenizer is None :
            self._initialize()

        return self._tokenizer


    def save(self) :
        """Save the pretrained tokenizer to a directory that contains all the data related to the used dataset.
        """
        if self._tokenizer is None :
            self._initialize()
        
        self._tokenizer.save_pretrained(self._tokenizer_path)