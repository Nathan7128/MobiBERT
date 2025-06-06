"""
This Python module contains the implementation of the custom Hugging Face tokenizers used to process trajectory data (spatio-temporal sequences).
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

import sys
sys.path.append("geo_stage2025")

import os

from abc import ABC, abstractmethod

from functools import partial

from tokenizers import ByteLevelBPETokenizer
from tokenizers.processors import BertProcessing

from transformers import AutoTokenizer, RobertaTokenizerFast, DebertaTokenizerFast, PreTrainedTokenizerBase

from datasets import Dataset


# Internal libraries

from pipeline.utils import get_module_classes
from pipeline.traj_tokenizers.utils import batch_iterator
from pipeline.hf_datasets.datasets import HuggingFaceDataset

# --------------------------------------------------------- CLASS IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

class TrajTokenizer(ABC) :
    
    def __init__(self, tokenizer_name : str, dataset : HuggingFaceDataset = None, vocab_size : int = None,
                 sequences_max_length : int = None):
        """Class that implements and trains a Hugging Face Tokenizer associated with a trajectory dataset.

        This tokenizer is initialized and pre-trained within this class,
        and can be used to tokenize encoded spatio-temporal sequences.  
        Each tokenizer can have multiple versions (one per dataset).  
        If a tokenizer with the same "tokenizer_name" already exists for the
        same dataset, it will automatically be loaded from files.

        Args:
            tokenizer_name (str): Name of the tokenizer used for storage.
            dataset (HuggingFaceDataset, optional): Hugging Face dataset used to train the tokenizer. Defaults to None.
            vocab_size (int, optional): Size of the tokenizer vocabulary. Defaults to None.
            sequences_max_length (int, optional): Maximum number of tokens per sequence. Defaults to None.
        """

        if dataset is None:
            raise ValueError("Error: you must specify a HuggingFaceDataset to instantiate your tokenizer!")

        # Final Hugging Face tokenizer
        self._tokenizer : PreTrainedTokenizerBase = None

        self._vocab_size = vocab_size
        self._sequences_max_length = sequences_max_length

        # Path to the specified dataset
        dataset_path = os.path.dirname(dataset.get_path())
        # Name of the tokenizer
        self._name = tokenizer_name
        # Path to the tokenizer
        self._tokenizer_path = os.path.join(dataset_path, tokenizer_name)
        # Get the Hugging Face dataset object
        self._dataset = dataset.get_hf_dataset()

        if os.path.exists(self._tokenizer_path) :
            # Load the saved tokenizer
            self._load_saved_tokenizer()


    @staticmethod
    def load_from_file():
        tokenizer_classes = get_module_classes(module = sys.modules[__name__])
        return tokenizer_classes
        


    def _load_saved_tokenizer(self):
        print("\nThis Tokenizer already exists in your local data. Loading...\n")
        self._tokenizer = AutoTokenizer.from_pretrained(self._tokenizer_path)
        self._vocab_size = self._tokenizer.vocab_size
        self._sequences_max_length = self._tokenizer.model_max_length


    @abstractmethod
    def _initialize(self) :
        """Method that creates and trains the tokenizer.

        This method must be implemented in subclasses of TrajTokenizer, as the tokenizer architecture depends on
        the tokenization algorithm, special tokens, post-processing method, and other components.
        """
        print("\nINITIALIZING TOKENIZER...\n")


    def get_name(self):
        """Return the name of the TrajTokenizer instance.
        """
        return self._name


    def get_hf_tokenizer(self) :
        """Return the Hugging Face pre-trained tokenizer.
        """
        if self._tokenizer is None :
            self._initialize()

        return self._tokenizer


    def save(self) :
        """Save the Hugging Face pre-trained tokenizer to a directory that contains all the data related to the used dataset.
        """
        if self._tokenizer is None :
            self._initialize()
        
        self._tokenizer.save_pretrained(self._tokenizer_path)


    def tokenize_sequence(self, sequence, truncation = True, padding_method = "max_length"):
        """Return a tokenized version of the given text sequence.

        The input text sequence should be contained in the "text" column of the dataset.

        Args:
            sequence (_type_): Text sequence to tokenize (e.g., encoded spatio-temporal sequence)
            truncation (bool, optional): Whether to truncate the sequence if it is too long. Defaults to True.
            padding_method (str, optional): Padding strategy to use. Defaults to "max_length".
        """
        if self._tokenizer is None :
            self._initialize()

        return self._tokenizer(text = sequence["text"], truncation = truncation, padding = padding_method,
                               max_length = self._sequences_max_length)
    

    def get_sequence_max_length(self):
        """Return the maximum length of the tokenized sequences.
        """
        return self._sequences_max_length
    

    def get_vocab_size(self):
        """Return the size of the token vocabulary (the number of possible tokens).
        """
        return self._vocab_size
    

    def tokenize_dataset(self, dataset : Dataset, truncation = True, padding_method = "max_length"):
        """Return a tokenized version of the text sequences in the given dataset.

        The input text sequences should be contained in the "text" column of the dataset.

        Args:
            dataset (Dataset): Dataset to tokenize
            truncation (bool, optional): Whether to truncate the sequences that are too long. Defaults to True.
            padding_method (str, optional): Padding strategy to use. Defaults to "max_length".
        """
        if self._tokenizer is None :
            self._initialize()

        tokenizer_sequence_function = partial(
            self.tokenize_sequence,
            truncation = truncation,
            padding_method = padding_method,
            )
        
        return dataset.map(tokenizer_sequence_function, batched=True)



class RobertaTrajTokenizer(TrajTokenizer) :

    def __init__(self, tokenizer_name = "roberta_tokenizer", dataset = None, vocab_size = 52000,
                 sequences_max_length = 512):
        """Class that inherits from TrajTokenizer and represents the Tokenizer used by a Roberta model.

        See the TrajTokenizer documentation for additional information.
        """
        super().__init__(tokenizer_name, dataset, vocab_size, sequences_max_length)

    
    def _initialize(self):
        super()._initialize()
        
        # Initialize the tokenization algorithm
        BPE_tokenizer = ByteLevelBPETokenizer()

        # Train the initial tokenizer with the dataset
        BPE_tokenizer.train_from_iterator(
            batch_iterator(batch_size = 1000, dataset = self._dataset),
            vocab_size=self._vocab_size,
            special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
        )

        # Create the final tokenizer with the correct architecture
        tokenizer = RobertaTokenizerFast(
            tokenizer_object=BPE_tokenizer._tokenizer,
            # Special tokens
            unk_token="<unk>",
            pad_token="<pad>",
            cls_token="<s>",
            sep_token="</s>",
            mask_token="<mask>"
        )

        # Define the tokenizer's characteristics
        tokenizer.padding_side = "right"
        tokenizer.truncation_side = "right"
        tokenizer.model_max_length = self._sequences_max_length

        # Define the post-processing method
        tokenizer._tokenizer.post_processor = BertProcessing(
            ("</s>", BPE_tokenizer.token_to_id("</s>")),
            ("<s>", BPE_tokenizer.token_to_id("<s>")),
        )

        self._tokenizer = tokenizer



class DebertaTrajTokenizer(TrajTokenizer) :

    def __init__(self, tokenizer_name = "deberta_tokenizer", dataset = None, vocab_size = 52000,
                 sequences_max_length = 512):
        """Class that inherits from TrajTokenizer and represents the Tokenizer used by a Deberta model.

        See the TrajTokenizer documentation for additional information.
        """
        super().__init__(tokenizer_name, dataset, vocab_size, sequences_max_length)

    
    def _initialize(self):
        super()._initialize()

        # Initialize the tokenization algorithm
        BPE_tokenizer = ByteLevelBPETokenizer()

        # Train the initial tokenizer with the dataset
        BPE_tokenizer.train_from_iterator(
            batch_iterator(batch_size = 1000, dataset = self._dataset),
            vocab_size=self._vocab_size,
            special_tokens=["[CLS]", "[SEP]", "[SEP]", "[UNK]", "[PAD]", "[MASK]"]
        )

        # Create the final tokenizer with the correct architecture
        tokenizer = DebertaTokenizerFast(
            tokenizer_object=BPE_tokenizer._tokenizer,
            # Special tokens
            bos_token = "[CLS]",
            eos_token = "[SEP]",
            sep_token = "[SEP]",
            cls_token = "[CLS]",
            unk_token = "[UNK]",
            pad_token="[PAD]",
            mask_token="[MASK]"
        )

        # Define the tokenizer's characteristics
        tokenizer.padding_side = "right"
        tokenizer.truncation_side = "right"
        tokenizer.model_max_length = self._sequences_max_length

        # Define the post-processing method
        tokenizer._tokenizer.post_processor = BertProcessing(
            ("[SEP]", BPE_tokenizer.token_to_id("[SEP]")),
            ("[CLS]", BPE_tokenizer.token_to_id("[CLS]")),
        )

        self._tokenizer = tokenizer

# --------------------------------------------------------- FUNCTION IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

# def load_from_file(tokenizer_path : str = None):
#     tokenizer_classes = 
#     tokenizer = 
#     self._tokenizer = AutoTokenizer.from_pretrained(self._tokenizer_path)
#     self._vocab_size = self._tokenizer.vocab_size
#     self._sequences_max_length = self._tokenizer.model_max_length 