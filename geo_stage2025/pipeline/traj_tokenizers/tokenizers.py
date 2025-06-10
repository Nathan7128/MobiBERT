"""
This Python module contains the implementation of the custom Hugging Face tokenizers used to process trajectory data (spatio-temporal sequences).
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

import sys
sys.path.append("geo_stage2025")
import os
import json
from abc import ABC, abstractmethod
from functools import partial

from tokenizers import ByteLevelBPETokenizer
from tokenizers.processors import BertProcessing
from transformers import AutoTokenizer, RobertaTokenizerFast, DebertaTokenizerFast, PreTrainedTokenizerBase
from datasets import Dataset

# Internal libraries

from pipeline.utils import get_module_classes
from pipeline.traj_tokenizers.utils import batch_iterator, tokenizers_dir, hf_tokenizer_dirname, extra_info_filename
from pipeline import hf_traj_datasets
from pipeline.hf_traj_datasets.datasets import HuggingFaceTrajDataset

# --------------------------------------------------------- CLASS IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

class TrajTokenizer(ABC) :
    """Class that implements and trains a Hugging Face Tokenizer associated with a trajectory dataset.

    This tokenizer is initialized and pre-trained within this class,
    and can be used to tokenize encoded spatio-temporal sequences.  
    Each tokenizer can have multiple versions (one per dataset).  

    Args:
        tokenizer_name (str): Name of the tokenizer used for storage.
        dataset (HuggingFaceTrajDataset, optional): Trajectory dataset used to train the tokenizer. Defaults to None.
        vocab_size (int, optional): Size of the tokenizer vocabulary. Defaults to None.
        sequences_max_length (int, optional): Maximum number of tokens per sequence. Defaults to None.
    """

    def __init__(self, tokenizer_name : str, dataset : HuggingFaceTrajDataset = None, vocab_size : int = None,
                 sequences_max_length : int = None):
        if dataset is None:
            raise ValueError("Error: You must specify a HuggingFaceDataset to instantiate your tokenizer!")
        
        if vocab_size is None or sequences_max_length is None:
            raise ValueError("Error: You must specify the size of the token vocabulary and the maximum length of the sequences!")

        # Name of the tokenizer
        self._name = tokenizer_name
        # Directory containing the TrajTokenizer data
        self._tokenizer_dir = os.path.join(tokenizers_dir, dataset.get_name(), tokenizer_name)
        # Path to the Hugging Face tokenizer
        self._hf_tokenizer_path = os.path.join(self._tokenizer_dir, hf_tokenizer_dirname)
        # Path to the JSON file containing additional information about the TrajTokenizer instance
        self._extra_info_path = os.path.join(self._tokenizer_dir, extra_info_filename)

        # Final Hugging Face tokenizer
        self._hf_tokenizer : PreTrainedTokenizerBase = None

        self._vocab_size = vocab_size
        self._sequences_max_length = sequences_max_length

        # HuggingFaceTrajDataset instance
        self._dataset = dataset
        # Hugging Face dataset instance
        self._hf_dataset = dataset.get_hf_dataset() if os.path.exists(dataset.get_dir()) else None


    @staticmethod
    def load_from_file(tokenizer_dir : str = None):
        if not(os.path.exists(tokenizer_dir)):
            raise FileNotFoundError("Error: No TrajTokenizer is stored here!")
    
        extra_info_path = os.path.join(tokenizer_dir, extra_info_filename)
        with open(extra_info_path, "r") as f:
            extra_info = json.load(f)

        tokenizer_classes = get_module_classes(sys.modules[__name__])
        tokenizer_class : type[TrajTokenizer] = tokenizer_classes[extra_info["class"]]

        dataset_dir = extra_info["dataset_dir"]
        if os.path.exists(dataset_dir):
            dataset = HuggingFaceTrajDataset.load_from_file(dataset_dir = dataset_dir)
        else :
            dataset_name = extra_info["dataset_name"]
            dataset_classes = get_module_classes(hf_traj_datasets)
            dataset_class : type[HuggingFaceTrajDataset] = dataset_classes[extra_info["dataset_class"]]
            dataset = dataset_class(dataset_name = dataset_name)

        hf_tokenizer_path = os.path.join(tokenizer_dir, hf_tokenizer_dirname)
        hf_tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path = hf_tokenizer_path)
        vocab_size = hf_tokenizer.vocab_size
        sequences_max_length = hf_tokenizer.model_max_length

        tokenizer = tokenizer_class(tokenizer_name = extra_info["name"], dataset = dataset, vocab_size = vocab_size,
                                    sequences_max_length = sequences_max_length)
        tokenizer._hf_tokenizer = hf_tokenizer
        
        return tokenizer


    def save(self) :
        """Save the Hugging Face pre-trained tokenizer to a directory that contains all the data related to the used dataset.
        """
        if self._hf_tokenizer is None :
            self._initialize()

        if os.path.exists(self._tokenizer_dir):
            raise FileExistsError(f"""Error: this TrajTokenizer already exists: {self._tokenizer_dir}!
                                  Please delete it from your files or load it using TrajTokenizer.load_from_file method.""")
        
        if not(os.path.exists(self._dataset.get_dir())):
            print("The HuggingFaceTrajDataset associated with this tokenizer is not saved yet.\nSaving the dataset...")
            self._dataset.save()

        self._hf_tokenizer.save_pretrained(self._hf_tokenizer_path)

        extra_info = {
            "name" : self._name,
            "class" : self.__class__.__name__,
            "dataset_dir" : self._dataset.get_dir(),
            "dataset_name" : self._dataset.get_name(),
            "dataset_class" : self._dataset.__class__.__name__
        }

        with open(self._extra_info_path, "w") as f:
            json.dump(obj = extra_info, fp = f)
        

    @abstractmethod
    def _initialize(self) :
        """Method that creates and trains the tokenizer.

        This method must be implemented in subclasses of TrajTokenizer, as the tokenizer architecture depends on
        the tokenization algorithm, special tokens, post-processing method, and other components.
        """
        if self._hf_dataset is None:
            print("The HuggingFaceTrajDataset associated with this TrajTokenizer has not "
                    "been saved or has been deleted from your local data.\nThen, it will now be created...")
            self._hf_dataset = self._dataset.get_hf_dataset()
        print("\nINITIALIZING HUGGING FACE TOKENIZER...\n")


    def get_name(self):
        """Return the name of the TrajTokenizer instance.
        """
        return self._name
    

    def get_dir(self):
        """_summary_
        """
        return self._tokenizer_dir


    def get_hf_tokenizer(self) :
        """Return the Hugging Face pre-trained tokenizer.
        """
        if self._hf_tokenizer is None :
            self._initialize()

        return self._hf_tokenizer
    

    def get_sequence_max_length(self):
        """Return the maximum length of the tokenized sequences.
        """
        return self._sequences_max_length
    

    def get_vocab_size(self):
        """Return the size of the token vocabulary (the number of possible tokens).
        """
        return self._vocab_size


    def tokenize_sequence(self, sequence, truncation = True, padding_method = "max_length"):
        """Return a tokenized version of the given text sequence.

        The input text sequence should be contained in the "text" column of the dataset.

        Args:
            sequence (_type_): Sequence that contains the text to tokenize (e.g., encoded spatio-temporal sequence)
            truncation (bool, optional): Whether to truncate the sequence if it is too long. Defaults to True.
            padding_method (str, optional): Padding strategy to use. Defaults to "max_length".
        """
        if self._hf_tokenizer is None :
            self._initialize()

        return self._hf_tokenizer(text = sequence["text"], truncation = truncation, padding = padding_method,
                               max_length = self._sequences_max_length)
    

    def tokenize_dataset(self, dataset : Dataset, truncation = True, padding_method = "max_length"):
        """Return a tokenized version of the text sequences in the given dataset.

        The input text sequences should be contained in the "text" column of the dataset.

        Args:
            dataset (Dataset): Dataset to tokenize
            truncation (bool, optional): Whether to truncate the sequences that are too long. Defaults to True.
            padding_method (str, optional): Padding strategy to use. Defaults to "max_length".
        """
        if self._hf_tokenizer is None :
            self._initialize()

        tokenizer_sequence_function = partial(
            self.tokenize_sequence,
            truncation = truncation,
            padding_method = padding_method,
            )
        
        return dataset.map(tokenizer_sequence_function, batched=True)



class RobertaTrajTokenizer(TrajTokenizer) :
    """Class that inherits from TrajTokenizer and represents the Tokenizer used by a Roberta model.

    See the TrajTokenizer documentation for additional information.

    Args:
        tokenizer_name (str, optional): _description_. Defaults to "roberta_tokenizer".
        dataset (_type_, optional): _description_. Defaults to None.
        vocab_size (int, optional): _description_. Defaults to 52000.
        sequences_max_length (int, optional): _description_. Defaults to 512.
    """

    def __init__(self, tokenizer_name = "roberta_tokenizer", dataset = None, vocab_size = 52000,
                 sequences_max_length = 512):
        super().__init__(tokenizer_name, dataset, vocab_size, sequences_max_length)

    
    def _initialize(self):
        super()._initialize()
        
        # Initialize the tokenization algorithm
        BPE_tokenizer = ByteLevelBPETokenizer()

        # Train the initial tokenizer with the dataset
        BPE_tokenizer.train_from_iterator(
            batch_iterator(batch_size = 1000, dataset = self._hf_dataset),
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

        self._hf_tokenizer = tokenizer



class DebertaTrajTokenizer(TrajTokenizer) :
    """Class that inherits from TrajTokenizer and represents the Tokenizer used by a Deberta model.

    See the TrajTokenizer documentation for additional information.

    Args:
        tokenizer_name (str, optional): _description_. Defaults to "deberta_tokenizer".
        dataset (_type_, optional): _description_. Defaults to None.
        vocab_size (int, optional): _description_. Defaults to 52000.
        sequences_max_length (int, optional): _description_. Defaults to 512.
    """

    def __init__(self, tokenizer_name = "deberta_tokenizer", dataset = None, vocab_size = 52000,
                 sequences_max_length = 512):
        super().__init__(tokenizer_name, dataset, vocab_size, sequences_max_length)

    
    def _initialize(self):
        super()._initialize()

        # Initialize the tokenization algorithm
        BPE_tokenizer = ByteLevelBPETokenizer()

        # Train the initial tokenizer with the dataset
        BPE_tokenizer.train_from_iterator(
            batch_iterator(batch_size = 1000, dataset = self._hf_dataset),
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

        self._hf_tokenizer = tokenizer