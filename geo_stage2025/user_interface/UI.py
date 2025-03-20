#----------------------------------------------------- Importing libraries -------------------------------------------------------------------------------------------------------------------

import gradio as gr
import pandas as pd
from datetime import datetime

# Importing functions from the "app.py" module
from app import *



#--------------------------------------------- Importing data into Pandas Dataframes -------------------------------------------------------------------------------------------------------------------

# T-Drive dataset
tdrive_df = import_tdrive_df()

# Geolife dataset
geolife_df = import_geolife_df()

datasets_dictionnary = {"T-Drive" : tdrive_df, "Geolife" : geolife_df}



#------------------------------------------------- User Interface implementation -------------------------------------------------------------------------------------------------------------------

with gr.Blocks() as demo :
    initial_data = gr.State(pd.DataFrame(columns = geolife_df.columns))
    filtered_data = gr.State(pd.DataFrame(columns = geolife_df.columns))

    with gr.Sidebar() :
        gr.Markdown(value = "<div style='text-align: center; font-size: 20px;'>Filters</div>")

        dataset_type = gr.Radio(choices = datasets_dictionnary.keys(), label = "Dataset")

        user_ids_list = gr.Dropdown(visible = False, value = [], multiselect = True)

        min_date = gr.DateTime(visible = False, type = "string", label = "From")

        max_date = gr.DateTime(visible = False, type = "string", label = "To")

    trajectories_map = gr.Plot(visible = False)


    @dataset_type.change(inputs = dataset_type, outputs = [initial_data, user_ids_list])
    def switch_dataset(dataset_type) :
        dataframe = tdrive_df if dataset_type == "T-Drive" else geolife_df

        unique_user_ids_list = dataframe.uid.unique().tolist()

        return dataframe, gr.update(choices = unique_user_ids_list, visible = True)
    

    @gr.on(triggers = [user_ids_list.change, min_date.change, max_date.change],
           inputs = [initial_data, user_ids_list, min_date, max_date],
           outputs = [filtered_data, min_date, max_date])
    def filter_data(initial_data, user_ids_list, min_date, max_date) :
        new_dataframe = initial_data[initial_data.uid.isin(user_ids_list)]

        min_possible_date = new_dataframe.ts.min()
        max_possible_date = new_dataframe.ts.max()

        min_date = min_possible_date if min_date is None else str_to_timestamp(min_date)
        max_date = max_possible_date if max_date is None else str_to_timestamp(max_date)

        new_min_date = max(min_possible_date, min(min_date, max_date))
        new_max_date = min(max_possible_date, max(new_min_date, max_date))

        new_dataframe = new_dataframe[(new_dataframe.ts >= new_min_date) & (new_dataframe.ts < new_max_date)]

        return (new_dataframe,
            gr.update(visible = True, value = new_min_date, label = f"From (min : {timestamp_to_str(min_possible_date)})"),
            gr.update(visible = True, value = new_max_date, label = f"To (max : {timestamp_to_str(max_possible_date)})"))
    

    @filtered_data.change(inputs = [filtered_data], outputs = trajectories_map)
    def display_map(filtered_data) :
        map_visibility = len(filtered_data) > 0
        map_figure = create_map(filtered_data)

        return gr.update(visible = map_visibility, value = map_figure)

    
demo.launch()