import sys
import os
from tqdm import tqdm
import pandas as pd
import concurrent.futures
import geohash2

from geo_stage2025.data.datasets.dataloaders import DataLoader, GeolifeDataLoader, GowallaDataLoader
from geo_stage2025.data.datasets.dataset import Dataset

from datasets import Dataset as hugging_face_dataset

from abc import ABC, abstractmethod



class DataProcessor(ABC) :
    """Class that allows processing data from a trajectory dataset (Geolife, Gowalla, etc.) before converting it into a Hugging Face dataset.
    """

    def __init__(self):
        # Trajectory dataframe
        self.__dataframe = None
        # Precision used to simplify trajectories based on their timestamp
        self.__timestamp_rounding = None
        # Size of the temporal window used to create the locations sequences
        self.__temporal_window = None
        # Lag between 2 locations sequences created
        self.__temporal_lag = None


    def __round_timestamp(self, dataframe : pd.DataFrame) :
        """Simplify the locations for each user: this allows removing locations that are temporaly close (based on a selected time precision)
        in order to reduce the number of locations and thus the amount of data.
        
        These locations, being temporally close,  are considered "repetitive", which is why we group them.
        """
        # Round the timestamp
        dataframe['ts'] = (dataframe['ts'] // self.__timestamp_rounding).astype('int64')
        dataframe['ts'] *= self.__timestamp_rounding

        # Aggregate/merge locations with the same rounded timestamp by attributing them their average longitude and latitude
        simplified_dataframe = dataframe.groupby(['uid', 'ts']).agg({'latitude': 'mean', 'longitude': 'mean'}).reset_index()

        return simplified_dataframe
    

    def __coordinates_encoding(self, dataframe : pd.DataFrame) :
        """Encode coordinated (longitude and latitude) associated with each locations using GeoHash encoding.
        """
        dataframe['geohash'] = dataframe.apply(lambda x: geohash2.encode(x['latitude'], x['longitude'], precision = 8), axis=1)

        return dataframe


    def process(self, dataframe : pd.DataFrame) :
        self.__dataframe = dataframe

        simplified_dataframe = self.__round_timestamp()

    @abstractmethod
    def __create_sequences(self):
        """Create encoded location sequences by duplicating users' aggregated trajectories based on a temporal window and a temporal lag.

        This corresponds to basic time series creation, allowing an increase in the amount of input sent to the model.
        """
        raise NotImplementedError("create_sequences method must be implemented!")