import sys
sys.path.append("geo_stage2025")

import os

from pipeline.hf_datasets.datasets import HuggingFaceDataset

from abc import ABC, abstractmethod

from tokenizers import ByteLevelBPETokenizer
from tokenizers.processors import BertProcessing

from transformers import AutoTokenizer, RobertaTokenizerFast, DebertaTokenizerFast, PreTrainedTokenizerBase

from pipeline.traj_tokenizers.utils import batch_iterator



class TrajTokenizer(ABC) :
    
    def __init__(self, tokenizer_name : str, hf_dataset : HuggingFaceDataset):
        """Class that implements and trains a Hugging Face Tokenizer associated with a trajectory dataset.

        This tokenizer is initialized and pre-trained within this class,
        and can be used to tokenize encoded spatio-temporal sequences.

        Args:
            tokenizer_name (str): Name of the tokenizer used for storage.
            hf_dataset (HuggingFaceDataset): Hugging Face dataset used to train the tokenizer.
        """
        # Final tokenizer
        self._tokenizer : PreTrainedTokenizerBase = None

        # Path to the specified dataset
        dataset_path = os.path.dirname(hf_dataset.get_dataset_path())
        # Path to the tokenizer directory
        self._tokenizer_path = os.path.join(dataset_path, tokenizer_name)
        # Get the Hugging Face dataset object
        self._dataset = hf_dataset.get_hf_dataset()

        if os.path.exists(self._tokenizer_path) :
            # Load the saved tokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self._tokenizer_path)


    @abstractmethod
    def _initialize(self) :
        """Method that creates and trains the tokenizer.

        This method must be implemented in subclasses of TrajTokenizer, as the tokenizer architecture depends on
        the tokenization algorithm, special tokens, post-processing method, and other components.
        """
        print("\nINITIALIZING TOKENIZER...\n")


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



class RobertaTrajTokenizer(TrajTokenizer) :
    def __init__(self, tokenizer_name = "roberta_tokenizer", hf_dataset = None):
        super().__init__(tokenizer_name, hf_dataset)

    
    def _initialize(self):
        super()._initialize()
        
        # Initialize the tokenization algorithm
        BPE_tokenizer = ByteLevelBPETokenizer()

        # Train the initial tokenizer with the dataset
        BPE_tokenizer.train_from_iterator(
            batch_iterator(batch_size = 1000, dataset = self._dataset),
            vocab_size=52000,
            special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
        )

        # Create the final tokenizer with the correct architecture
        tokenizer = RobertaTokenizerFast(
            tokenizer_object=BPE_tokenizer,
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
        tokenizer.model_max_length = 512

        # Define the post-processing method
        tokenizer._tokenizer.post_processor = BertProcessing(
            ("</s>", BPE_tokenizer.token_to_id("</s>")),
            ("<s>", BPE_tokenizer.token_to_id("<s>")),
        )

        self._tokenizer = tokenizer



class DebertaTrajTokenizer(TrajTokenizer) :
    def __init__(self, tokenizer_name = "deberta_tokenizer", hf_dataset = None):
        super().__init__(tokenizer_name, hf_dataset)

    
    def _initialize(self):
        super()._initialize()

        # Initialize the tokenization algorithm
        BPE_tokenizer = ByteLevelBPETokenizer()

        # Train the initial tokenizer with the dataset
        BPE_tokenizer.train_from_iterator(
            batch_iterator(batch_size = 1000, dataset = self._dataset),
            vocab_size=52000,
            special_tokens=["[CLS]", "[SEP]", "[SEP]", "[UNK]", "[PAD]", "[MASK]"]
        )

        # Create the final tokenizer with the correct architecture
        tokenizer = DebertaTokenizerFast(
            tokenizer_object=BPE_tokenizer,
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
        tokenizer.model_max_length = 512

        # Define the post-processing method
        tokenizer._tokenizer.post_processor = BertProcessing(
            ("[SEP]", BPE_tokenizer.token_to_id("[SEP]")),
            ("[CLS]", BPE_tokenizer.token_to_id("[CLS]")),
        )

        self._tokenizer = tokenizer