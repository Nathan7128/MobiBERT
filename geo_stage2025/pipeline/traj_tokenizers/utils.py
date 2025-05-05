# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# This Python module contains the implementation of all functions used in the "tokenizers.py" module
#   - Trajectory simplification
#   - Coordinates encoding
#   - And more...
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

from datasets import Dataset



def batch_iterator(batch_size = 1000, dataset : Dataset = None) :
    """Return the "text" data of the dataset by batch, allowing for memory relief.

    Args:
        batch_size (int, optional): Number of sequence returned per call of this function. Defaults to 1000.
        dataset (Dataset, optional): Hugging Face dataset containing the data to process. Defaults to None.
    """
    for i in range(0, len(dataset), batch_size):
        # This yields a list of text examples.
        yield dataset[i : i + batch_size]["text"]