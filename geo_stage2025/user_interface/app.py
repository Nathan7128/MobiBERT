"""
This module contains all the functions that are used in the User Interface program "UI.py"
"""


#----------------------------------------------------- Importing libraries -------------------------------------------------------------------------------------------------------------------

import pandas as pd
from datetime import datetime
import plotly.express as px
import plotly

# Adding the packages of our library
import os, sys

import plotly.graph_objects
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
    to_str = str(to_datetime)
    return to_str


def str_to_timestamp(date_str : str) -> float :
    to_datetime = datetime.strptime(date_str, "%Y-%m-%d %H:%M:%S")
    to_timestamp = to_datetime.timestamp()
    return to_timestamp


def update_min_date(dataframe : pd.DataFrame, current_min_date : float) -> float :
    min_possible_date = dataframe.ts.min()
    new_min_date = max(current_min_date, min_possible_date)

    return new_min_date


def update_max_date(dataframe : pd.DataFrame, current_max_date : float) -> float :
    max_possible_date = dataframe.ts.max()
    new_max_date = min(current_max_date, max_possible_date)

    return new_max_date


def create_map(dataframe : pd.DataFrame) -> plotly.graph_objects.Figure :
    fig = px.line_map(dataframe, lat = "latitude", lon = "longitude", color = "uid", line_group = "tid", height = 800,
                map_style = "open-street-map", title = "Map of the trajectories from the Geolife dataset")
    fig.update_traces(line = {"width" : 2.5})
    fig.update_layout(margin = {"b" : 0, "r" : 0, "t" : 10, "l" : 0}, title = {"x" : 0.5, "font" : {"color" : "black"}},
                    showlegend = True)
        
    return fig