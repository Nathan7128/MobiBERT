from abc import ABC, abstractmethod

import pandas as pd

import geohash2



class Processor(ABC) :
    """Apply a data processing on a trajectory dataframe.
    """

    @abstractmethod
    def process(self, dataframe : pd.DataFrame):
        """Apply the data processing on the dataframe passed as a parameter.

        This method directly modifies the dataframe passed as a parameter, instead of returning it after processing.
        """
        raise NotImplementedError("process method must be implemented!")
    


class TimeStampProcessor(Processor):
    """Simplify the locations for each user: this allows removing locations that are temporaly close (based on a selected time precision)
    in order to reduce the number of locations and thus the amount of data.
    
    These locations, being temporally close,  are considered "repetitive", which is why we group them.
    """
    def __init__(self, timestamp_rounding : int):
        """
        Args:
            timestamp_rounding (int): Precision (in seconds) used to round the timestamp.
        """
        self.__timestamp_rounding = timestamp_rounding


    def process(self, dataframe : pd.DataFrame):
        # Round the timestamp
        dataframe['ts'] = (dataframe['ts'] // self.__timestamp_rounding).astype('int64')
        dataframe['ts'] *= self.__timestamp_rounding

        # Aggregate/merge locations with the same rounded timestamp by attributing them their average longitude and latitude
        dataframe = dataframe.groupby(['uid', 'ts']).agg({'latitude': 'mean', 'longitude': 'mean'}).reset_index()
    


class GeoHashEncoder(Processor):
    """Encode coordinated (longitude and latitude) associated with each locations using GeoHash encoding.

    Its proccesing method consists of adding a columns that contains encoded coordinates to the dataframe passed as a parameter.
    """
    def __init__(self, encoding_precision : int = 8):
        """_summary_

        Args:
            encoding_precision (int, optional): _description_. Defaults to 8.
        """
        self.__encoding_precision = encoding_precision


    def process(self, dataframe : pd.DataFrame):
        dataframe['geohash'] = dataframe.apply(lambda x: geohash2.encode(x['latitude'], x['longitude'],
                                                                                 precision = self.__encoding_precision), axis=1)