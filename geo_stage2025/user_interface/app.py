"""
This module contains all the functions that are used in the User Interface program "UI.py"
"""


#----------------------------------------------------- Importing libraries -------------------------------------------------------------------------------------------------------------------

import pandas as pd
from datetime import datetime

# Adding the packages of our library
import os, sys
sys.path.append(os.path.abspath(os.getcwd()))
from geo_stage2025.data.datasets.dataloaders import GeolifeDataLoader, TDriveDataLoader
from geo_stage2025.data.datasets.dataset import Dataset



#--------------------------------------------------- Implementation of functions -------------------------------------------------------------------------------------------------------------------

def import_tdrive_df() -> pd.DataFrame :
    tdrive_dataset = Dataset(name='tdrive', dataloader=TDriveDataLoader())
    tdrive_df = tdrive_dataset.get_dataframe()

    return tdrive_df

def import_geolife_df() -> pd.DataFrame :
    geolife_dataset = Dataset(name='geolife', dataloader=GeolifeDataLoader())
    geolife_df = geolife_dataset.get_dataframe()
    
    return geolife_df

def timestamp_to_str(timestamp : float) -> str :
    to_datetime = datetime.fromtimestamp(timestamp)
    to_str = to_datetime.strftime("%Y-%m-%d %H:%M:%S")
    return to_str

def str_to_timestamp(date_str : str) -> float :
    to_datetime = datetime.strptime(date_str, "%Y-%m-%d %H:%M:%S")
    return to_datetime.timestamp()