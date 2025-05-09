import os

import sys
sys.append("geo_stage2025")

from transformers import PreTrainedTokenizerBase

from datasets import Dataset


from pipeline.utils import library_data_path



_current_file = os.path.dirname(__file__)
"""Path to the current file."""

models_path = os.path.join(library_data_path, "models")
"""Path to the model's storage directory."""

model_checkpoints_path = os.path.join(models_path, "model_checkpoints")
"""Path to the model's checkpoins storage directory."""



def tokenize_dataset(dataset : Dataset, tokenizer : PreTrainedTokenizerBase, max_length : int, padding_method = "max_length",
                     truncation = True, remove_dataset_columns = ["text", "label", "timestamps"]):
    tokenizer_sequence_function = partial(_tokenize_sequence,
                                          tokenizer = tokenizer,
                                          max_length = max_length,
                                          padding_method = padding_method,
                                          truncation = truncation)
    return dataset.map(function = _tokenize_sequence, batched = True)
