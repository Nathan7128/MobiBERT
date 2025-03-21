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
    if date_str is None :
        return date_str
    
    to_datetime = datetime.strptime(date_str, "%Y-%m-%d %H:%M:%S")
    to_timestamp = to_datetime.timestamp()
    return to_timestamp


def update_dates(dataframe : pd.DataFrame, current_min_date : None | float, current_max_date : None | float) :
    min_possible_date = dataframe.ts.min()
    max_possible_date = dataframe.ts.max()

    min_date = min_possible_date if current_min_date is None else current_min_date
    max_date = max_possible_date if current_max_date is None else current_max_date

    new_min_date = max(min_possible_date, min(min_date, max_date))
    new_max_date = min(max_possible_date, max(new_min_date, max_date))

    return min_possible_date, max_possible_date, new_min_date, new_max_date


def update_min_nb_locations(dataframe : pd.DataFrame, current_min_nb_locations : int) :
    # Calculation of the minimum and maximum number of locations per trajectory
    nb_location_by_tid = dataframe.groupby('tid').size()
    min_nb_locations_possible  = nb_location_by_tid.min()
    max_nb_locations_possible  = nb_location_by_tid.max()

    # Adjustment of the minimum number of locations selected by the user according to its value and
    # the minimum and maximum number of locations possibles
    min_nb_locations = min(max(int(current_min_nb_locations), min_nb_locations_possible), max_nb_locations_possible)

    return min_nb_locations_possible, max_nb_locations_possible, min_nb_locations


def update_min_duration(dataframe : pd.DataFrame, current_min_duration : int) :
    duration_by_tid = dataframe.groupby('tid').apply(lambda x: x['ts'].max() - x['ts'].min())
    min_duration_possible = int(duration_by_tid.min()/60)
    max_duration_possible = int(duration_by_tid.max()/60)

    min_duration = min(max(int(float(current_min_duration)), min_duration_possible), max_duration_possible)

    return min_duration_possible, max_duration_possible, min_duration



def create_map(dataframe : pd.DataFrame) -> plotly.graph_objects.Figure :
    fig = px.line_map(dataframe, lat = "latitude", lon = "longitude", color = "uid", line_group = "tid", height = 800,
                      map_style = "open-street-map", title = "Map of the trajectories from the Geolife dataset")
    fig.update_traces(line = {"width" : 2.5})
    fig.update_layout(margin = {"b" : 0, "r" : 0, "t" : 10, "l" : 0}, title = {"x" : 0.5, "font" : {"color" : "black"}},
                    showlegend = True)
        
    return fig