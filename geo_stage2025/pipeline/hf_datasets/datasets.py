import pandas as pd

from geo_stage2025.data.datasets.dataloaders import GeolifeDataLoader, GowallaDataLoader
from geo_stage2025.data.datasets.dataset import Dataset

from datasets import Dataset as hugging_face_dataset

from abc import ABC, abstractmethod

from trajectory_processors import round_timestamp, geohash_encode, create_sequences



class HuggingFaceDataset(ABC):
    def __init__(self):
        # Initial trajectory dataframe before processing it to create its Hugging Face version
        self.__initial_dataframe = None
        # Processed trajectory dataframe ready to be transform to a Hugging Face dataset
        self.__processed_dataframe = None
        # Hugging Face dataset that contains sequences that will be used as input of DL models
        self.__hf_dataset = None


    @abstractmethod
    def __load_data(self):
        """Load a dataframe containing organized trajectory data from a trajectory dataset (Geolife, Gowalla, etc.).

        The trajectory data must include the following columns:
            - Timestamp: "ts"
            - User ID: "uid"
            - Latitude: "latitude"
            - Longitude: "longitude"
        """
        raise NotImplementedError("load_data must be initialized!")
    

    @abstractmethod
    def __process_data(self):
        """Process the initial trajectory data by simplifying trajectories, creating sequences (time series) usable for the model, etc.

        The processed dataframe is ready to be transform to its Hugging Face version.
        """
        raise NotImplementedError("process_data must be initialized!")
    

    def __create_hf_dataset(self):
        """Transform a Pandas dataframe that contains processed trajectories (time series) to a Hugging Face dataset.
        """
        self.__hf_dataset = hugging_face_dataset.from_pandas(self.__processed_dataframe)
    

    def get_initial_dataframe(self) -> pd.DataFrame:
        """Return the Pandas dataframe that contains the initial trajectory data before processing.
        """
        return self.__initial_dataframe
    

    def get_processed_dataframe(self) -> pd.DataFrame:
        """Return the Pandas dataframe that contains the processed data, which is ready to be transform to its Hugging Face dataset version.
        """
        return self.__processed_dataframe
    

    def get_hf_dataset(self) -> hugging_face_dataset:
        """Return the Hugging Face dataset that contains processed trajectory data.
        """
        return self.__hf_dataset
    

    # def save_hg_dataset(self):

    


class GeolifeHFDataset(HuggingFaceDataset):
    def __load_data(self):
        dataloader = GeolifeDataLoader()
        trajectory_dataframe = dataloader.get_dataframe()
        return trajectory_dataframe
    
    def __process_data(self):
        processed_trajectories = round_timestamp(dataframe = self.__initial_dataframe, timestamp_rounding = 120)

        processed_trajectories = geohash_encode(dataframe = processed_trajectories, encoding_precision = 8)

        processed_trajectories = create_sequences(processed_trajectories, temporal_window = 3*60*60, temporal_lag = 20*60, use_threading = True)

        self.__processed_dataframe = processed_trajectories



class GowallaHFDataset(HuggingFaceDataset):
    def __load_data(self):
        dataloader = GowallaDataLoader()
        trajectory_dataframe = dataloader.get_dataframe()
        return trajectory_dataframe
    
    def __process_data(self):
        processed_trajectories = round_timestamp(dataframe = self.__initial_dataframe, timestamp_rounding = 120)

        processed_trajectories = geohash_encode(dataframe = processed_trajectories, encoding_precision = 8)

        processed_trajectories = create_sequences(processed_trajectories, temporal_window = 3*60*60, temporal_lag = 20*60, use_threading = False)

        self.__processed_dataframe = processed_trajectories