#----------------------------------------------------- Importing libraries -------------------------------------------------------------------------------------------------------------------

import gradio as gr
import pandas as pd
from datetime import datetime

# Importing functions from the "app.py" module
from app import *

# Importing filters from "filterers.py" module
from geo_stage2025.data.preprocessors.filterers import UserIdsFilter, TemporalIntervalFilter, MinNbLocationsFilter, MinDurationFilter, WeekdaysFilter



#--------------------------------------------- Importing data into Pandas Dataframes -------------------------------------------------------------------------------------------------------------------

# Command that allows the program to skip this part when this code is reloaded (after detecting changes)
if gr.NO_RELOAD :
    # T-Drive dataset
    tdrive_df = import_tdrive_df()

    # Geolife dataset
    geolife_df = import_geolife_df()

    datasets_dictionnary = {"T-Drive" : tdrive_df, "Geolife" : geolife_df}



#------------------------------------------------- User Interface implementation -------------------------------------------------------------------------------------------------------------------

with gr.Blocks() as demo :
# 1) Instanciation of State variables

    # Dataframe that contains all the initial data from the selected dataset
    initial_data = gr.State(pd.DataFrame(columns = geolife_df.columns))
    # Dataframe that contains the data filtered by the selected user ids
    filtered_by_users_data = gr.State(pd.DataFrame(columns = geolife_df.columns))
    # Dataframe obtained after applying all filters to the initial dataframe
    final_data = gr.State(pd.DataFrame(columns = geolife_df.columns))


# 2) Creation of Gradium components

    # Creation of the sidebars that contains the filters
    with gr.Sidebar(width = 430) :
        # Set the header of the sidebar
        gr.Markdown(value = "<div style='text-align: center; font-size: 20px;'>Filters</div>")

        # Choice of dataset
        dataset_type = gr.Radio(choices = datasets_dictionnary.keys(), label = "Dataset")

        # Choice of user ids
        user_ids_list = gr.Dropdown(visible = False, value = [], multiselect = True,
                                    label = "Users")

        # Choice of minimal date for trajectories
        min_date = gr.DateTime(visible = False, type = "string", label = "From")

        # Choice of maximal date for trajectories
        max_date = gr.DateTime(visible = False, type = "string", label = "To")

        # Choice of minimal number of locations (positions) per trajectory
        min_nb_locations = gr.Slider(visible = False, value = 1, label = "Minimum number of locations per trajectory",
                                     step = 1, show_reset_button = False)
        
        # Choice of the minimum duration of the trajectories (in minutes)
        min_duration = gr.Slider(visible = False, value = 0, label = "Minimum duration of the trajectories",
                                 step = 1, show_reset_button = False)

    # Map of the trajectories
    trajectories_map = gr.Plot(visible = False)

    def reset_components() :
        return 


# 3) Definition of the event listener functions

    # a) Change of dataset type
    def switch_dataset(dataset_type) :
        # Instanciation of the dataframe according to the user's choice
        dataframe = datasets_dictionnary[dataset_type]

        # List that contains all the (unique) user ids from the selected dataset
        unique_user_ids_list = dataframe.uid.unique().tolist()

        return (dataframe, gr.update(choices = unique_user_ids_list, value = [], visible = True))
    
    def reset_components() :
        return (pd.DataFrame(columns = geolife_df.columns), pd.DataFrame(columns = geolife_df.columns),
                gr.update(visible = False), gr.update(visible = False),
                )
    
    dataset_type.change(fn = switch_dataset, inputs = dataset_type, outputs = [initial_data, user_ids_list])
    

    # b) Filtering of user ids from the data and deduction of possible values for the other filters
    @user_ids_list.change(inputs = [initial_data, user_ids_list, min_date, max_date, min_nb_locations, min_duration],
        outputs = [filtered_by_users_data, min_date, max_date, min_nb_locations, min_duration])
    
    def update_user_ids(initial_data, user_ids_list, min_date, max_date, min_nb_locations, min_duration) :
        # Filtering of user ids
        filtered_data = UserIdsFilter(user_ids_list).filter(initial_data)

        # Extraction of the minimum and maximum dates for the selected users
        # We also update the minimum and maximum dates currently selected if they are outside possible dates
        result_update_dates = update_dates(filtered_data, str_to_timestamp(min_date), str_to_timestamp(max_date))
        min_possible_date, max_possible_date, min_date, max_date = result_update_dates

        # Calculation of the minimum and maximum number of locations per trajectory for the selected users
        result_update_min_nb_locations = update_min_nb_locations(filtered_data, min_nb_locations)
        min_nb_locations_possible, max_nb_locations_possible, min_nb_locations = result_update_min_nb_locations

        # Calculation of the minimum and maximum duration for the trajectories for the selected users
        result_update_min_duration = update_min_duration(filtered_data, min_duration)
        min_duration_possible, max_duration_possible, min_duration = result_update_min_duration

        return (filtered_data,
            gr.update(visible = True, value = min_date, label = f"From (min : {timestamp_to_str(min_possible_date)})"),
            gr.update(visible = True, value = max_date, label = f"To (max : {timestamp_to_str(max_possible_date)})"),
            gr.update(visible = True, minimum = min_nb_locations_possible, maximum = max_nb_locations_possible,
                      value = min_nb_locations),
            gr.update(visible = True, minimum = min_duration_possible, maximum = max_duration_possible,
                      value = min_duration))
    

    # c) Filtering of the data based on the user's choices for the filters (except for the user ids selection)
    @gr.on(triggers = [min_date.change, max_date.change, min_nb_locations.change, min_duration.change],
           inputs = [filtered_by_users_data, min_date, max_date, min_nb_locations, min_duration],
           outputs = [final_data, min_date, max_date])
    
    def filter_data(filtered_data, min_date, max_date, min_nb_locations, min_duration) :
        _, _, min_date, max_date = update_dates(filtered_data, str_to_timestamp(min_date), str_to_timestamp(max_date))

        filters = [TemporalIntervalFilter(min_date, max_date), MinNbLocationsFilter(int(min_nb_locations)),
                   MinDurationFilter(int(float(min_duration))*60)]
        for filter in filters :
            filtered_data = filter.filter(filtered_data)

        return filtered_data, gr.update(value = min_date), gr.update(value = max_date)
    

    @final_data.change(inputs = [final_data], outputs = trajectories_map)

    def display_map(final_data) :
        map_visibility = len(final_data) > 0
        map_figure = create_map(final_data)

        return gr.update(visible = map_visibility, value = map_figure)

    
demo.launch()