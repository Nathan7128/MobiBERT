"""
This Python module contains the implementation of the custom Hugging Face datasets used to train our Deep Learning models.
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

import os

import json

import sys
sys.path.append("geo_stage2025")

from abc import ABC, abstractmethod

import pandas as pd

from datasets import Dataset as hugging_face_dataset


# Internal libraries

from data.datasets.dataloaders import GeolifeDataLoader, GowallaDataLoader
from data.datasets.dataset import Dataset

from pipeline.utils import library_datasets_dir, get_module_classes
from pipeline.hf_datasets.trajectory_processors import round_timestamp, geohash_encode, create_sequences

# --------------------------------------------------------- VARIABLE DEFINITIONS -----------------------------------------------------------------------------------------------------------------------

hf_dataset_dir = "hf_dataset"
"""Name of the directory containing the Hugging Face dataset."""

extra_info_filename = "dataset_extra_info.json"
"""Name of the file containing extra information about the HuggingFaceTrajDataset instance."""

# --------------------------------------------------------- CLASS IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

class HuggingFaceTrajDataset(ABC):

    def __init__(self, dataset_name : str):
        """Class that implements a Hugging Face dataset associated with a trajectory dataset (Geolife, Gowalla, etc.).

        Each instance of this class allows retrieving the Pandas dataframe corresponding to the initial trajectory data,
        the dataframe of processed data (e.g., spatio-temporal data converted into spatio-temporal sequences composed of encoded coordinates)
        and the Hugging Face dataset version of the processed data.  
        This Hugging Face dataset aims to be used by a Deep Learning model (encoder).

        Args:
                dataset_name (str): Name of the Hugging Face dataset used for storage.
        """
        # Name of the dataset
        self._name = dataset_name
        # Directory containing the data associated with the HuggingFaceTrajDataset
        self._dataset_dir = os.path.join(library_datasets_dir, dataset_name)
        # Path to the Hugging Face dataset
        self._hf_dataset_path = os.path.join(self._dataset_dir, hf_dataset_dir)
        # Path to the JSON file containing additional information about the HuggingFaceTrajDataset instance
        self._extra_info_path = os.path.join(self._dataset_dir, extra_info_filename)
        
        # Initial trajectory dataframe before processing it to create its Hugging Face version
        self._initial_dataframe : pd.DataFrame = None
        # Processed trajectory dataframe ready to be transform to a Hugging Face dataset
        self._processed_dataframe : pd.DataFrame = None
        # Hugging Face dataset that contains sequences that will be used as input of DL models
        self._hf_dataset : Dataset = None

        # Dictionnary that maps an id (ranging from 0 to the number of unique users) to each user id
        self._labels_to_ids : dict[str, int] = None
        # Same dictionnary as "labels_to_ids" but with keys and values reversed
        self._ids_to_labels : dict[int, str] = None


    @staticmethod
    def load_from_file(dataset_dir : str = None):
        if not(os.path.exists(dataset_dir)):
            raise FileExistsError("Error: No HuggingFaceTrajDataset is stored here!")
    
        extra_info_path = os.path.join(dataset_dir, extra_info_filename)
        with open(extra_info_path, "r") as f:
            extra_info = json.load(f)
        
        dataset_classes = get_module_classes(sys.modules[__name__])
        dataset_class : type[HuggingFaceTrajDataset] = dataset_classes[extra_info["class"]]
        dataset = dataset_class(dataset_name = extra_info["name"])
        hf_dataset_path = os.path.join(dataset_dir, hf_dataset_dir)
        dataset._hf_dataset = hugging_face_dataset.load_from_disk(dataset_path = hf_dataset_path)

        return dataset
    

    def save(self) :
        """Save the Hugging Face dataset to a directory that contains all the data related to the used dataset.
        This method also saves additional information about the dataset, such as its specified name, the name of its class, etc.
        """
        # Create the Hugging Face dataset if it doesn't exist
        if self._hf_dataset is None :
            self._create_hf_dataset()

        # Save the dataset: exception if it already exists
        if os.path.exists(self._dataset_dir):
            raise FileExistsError(f"""Error: this HuggingFaceTrajDataset already exists : {self._dataset_dir}!
                                  Please delete it from your files or load it using HuggingFaceTrajDataset.load_from_file method.""")
        self._hf_dataset.save_to_disk(dataset_path = self._hf_dataset_path)

        extra_info = {
            "name" : self._name,
            "class" : self.__class__.__name__
        }

        with open(self._extra_info_path, "w") as f:
            json.dump(obj = extra_info, fp = f)
    

    @abstractmethod
    def _load_data(self):
        """Load a dataframe containing organized trajectory data from a trajectory dataset.

        The trajectory data must include the following columns:
            - Timestamp: "ts"
            - User ID: "uid"
            - Latitude: "latitude"
            - Longitude: "longitude"
        """
        print("\nINITIAL DATA LOADING...\n")
    

    @abstractmethod
    def _process_data(self):
        """Process the initial trajectory data (e.g., simplifying trajectories, creating sequences (time series) usable for the model, etc.)

        The processed dataframe is ready to be transform to its Hugging Face version.
        """
        # Load the initial data if it doesn't exist
        if self._initial_dataframe is None :
            self._load_data()

        print("\nDATA PROCESSING...\n")
    

    def _create_hf_dataset(self):
        """Transform a Pandas dataframe that contains processed trajectories (time series) to a Hugging Face dataset.
        """
        # Process the initial data if necessary
        if self._processed_dataframe is None :
            self._process_data()

        print("\nCREATING HUGGING FACE DATASET...\n")

        self._hf_dataset = hugging_face_dataset.from_pandas(self._processed_dataframe)


    def get_name(self):
        """Return the name of the HuggingFaceTrajDataset instance.
        """
        return self._name
    

    def get_initial_dataframe(self) -> pd.DataFrame:
        """Return the Pandas dataframe that contains the initial trajectory data before processing.
        """
        # Load the initial data if it doesn't exist
        if self._initial_dataframe is None :
            self._load_data()

        return self._initial_dataframe
    

    def get_processed_dataframe(self) -> pd.DataFrame:
        """Return the Pandas dataframe that contains the processed data, which is ready to be transform to its Hugging Face dataset version.
        """
        # Process the initial data if necessary
        if self._processed_dataframe is None :
            self._process_data()
        
        return self._processed_dataframe
    

    def get_hf_dataset(self) -> hugging_face_dataset:
        """Return the Hugging Face dataset that contains processed trajectory data.
        """
        # Create the Hugging Face dataset if it doesn't exist
        if self._hf_dataset is None :
            self._create_hf_dataset()
        
        return self._hf_dataset
    

    def get_users(self) :
        """Return a list containing all unique users ids included in the created Hugging Face dataset.
        """
        return list(set(self._hf_dataset["label"]))
    

    def get_nb_users(self) :
        """Return the number of unique user ids associated with the spatio-temporal sequences in the created Hugging Face dataset.
        """
        return len(self.get_users())
    

    def get_labels_to_ids(self) :
        """Return a dictionnary that maps an id (value) (ranging from 0 to the number of unique users) to each user id (key).
        """
        if self._labels_to_ids is None :
            self._labels_to_ids = {v: i for i, v in enumerate(self.get_users())}
        
        return self._labels_to_ids
    

    def get_ids_to_labels(self) :
        """Return a dictionnary that maps an id (key) (ranging from 0 to the number of unique users) to each user id (value).
        """
        if self._ids_to_labels is None :
            self._ids_to_labels = {i: v for v, i in self.get_labels_to_ids().items()}
        
        return self._ids_to_labels
        

    def get_dir(self) :
        """_summary_

        Returns:
            _type_: _description_
        """
        return self._dataset_dir

    

class GeolifeGeoHashed(HuggingFaceTrajDataset):

    def __init__(self, dataset_name : str = "geolife_geohashed"):
        """Class implementing a Hugging Face dataset associated with the Geolife dataset.

        This dataset class inherits from "HuggingFaceTrajDataset".
        Its main specificity lies in the data processing: trajectories are
        encoded using the GeoHash method.

        See the HuggingFaceTrajDataset documentation for additional information.

        Args:
            dataset_name (str): Name of the Hugging Face dataset used for storage.
        """
        super().__init__(dataset_name = dataset_name)

    
    def _load_data(self):
        super()._load_data()

        dataloader = Dataset(name='geolife', dataloader = GeolifeDataLoader())
        trajectory_dataframe = dataloader.get_dataframe()
        self._initial_dataframe = trajectory_dataframe
    

    def _process_data(self):
        super()._process_data()

        processed_trajectories = round_timestamp(dataframe = self._initial_dataframe, timestamp_rounding = 120)

        processed_trajectories = geohash_encode(dataframe = processed_trajectories, encoding_precision = 8)

        processed_trajectories = create_sequences(processed_trajectories, temporal_window = 3*60*60, temporal_lag = 20*60, use_threading = True)

        self._processed_dataframe = processed_trajectories



class GowallaGeoHashed(HuggingFaceTrajDataset):

    def __init__(self, dataset_name : str = "gowalla_geohashed"):
        """Class implementing a Hugging Face dataset associated with the Gowalla dataset.

        This dataset class inherits from "HuggingFaceTrajDataset".
        Its main specificity lies in the data processing: trajectories are
        encoded using the GeoHash method.

        See the HuggingFaceTrajDataset documentation for additional information.

        Args:
                dataset_name (str): Name of the Hugging Face dataset used for storage.
        """
        super().__init__(dataset_name = dataset_name)


    def _load_data(self):
        super()._load_data()

        dataloader = Dataset(name = "gowalla", dataloader = GowallaDataLoader())
        trajectory_dataframe = dataloader.get_dataframe()
        self._initial_dataframe = trajectory_dataframe
    
    
    def _process_data(self):
        super()._process_data()

        processed_trajectories = round_timestamp(dataframe = self._initial_dataframe, timestamp_rounding = 120)

        processed_trajectories = geohash_encode(dataframe = processed_trajectories, encoding_precision = 8)

        processed_trajectories = create_sequences(processed_trajectories, temporal_window = 3*60*60, temporal_lag = 20*60, use_threading = False)

        self._processed_dataframe = processed_trajectories