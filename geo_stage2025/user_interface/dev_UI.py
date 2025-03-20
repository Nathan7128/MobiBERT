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

    min_possible_date = gr.State()
    max_possible_date = gr.State()


    with gr.Sidebar() :
        gr.Markdown(value = "<div style='text-align: center; font-size: 20px;'>Filters</div>")

        dataset_type = gr.Radio(choices = datasets_dictionnary.keys(), label = "Dataset")

        user_ids_list = gr.Dropdown(visible = False, multiselect = True)

        min_date = gr.DateTime(visible = False, type = "string", label = "From")

        max_date = gr.DateTime(visible = False, type = "string", label = "To")


    trajectories_map = gr.Plot(visible = False)



    @dataset_type.change(inputs = dataset_type, outputs = [initial_data, user_ids_list, min_date, max_date])
    def switch_data_type(dataset_type) :
        dataframe = tdrive_df if dataset_type == "T-Drive" else geolife_df

        unique_user_ids_list = dataframe.uid.unique().tolist()

        min_date_data = timestamp_to_str(dataframe.ts.min())
        max_date_data = timestamp_to_str(dataframe.ts.max())

        return (dataframe, gr.Dropdown(choices = unique_user_ids_list, value = [], visible = True, interactive = True),
                min_date_data, max_date_data)
    

    @user_ids_list.change(inputs = [initial_data, user_ids_list, min_date, max_date], outputs = [filtered_data, min_date, max_date])
    def filter_user_ids(initial_data, user_ids, min_date, max_date) :
        new_dataframe = initial_data[initial_data.uid.isin(user_ids)]

        new_min_date = timestamp_to_str(update_min_date(new_dataframe, str_to_timestamp(min_date)))
        new_max_date = timestamp_to_str(update_max_date(new_dataframe, str_to_timestamp(max_date)))

        visibility_dates = len(new_dataframe) > 0

        return (new_dataframe, gr.DateTime(visible = visibility_dates, value = new_min_date, type = "string"),
                gr.DateTime(visible = visibility_dates, value = new_max_date, type = "string"))
    

    @gr.on(triggers = [min_date.change, max_date.change], inputs = [filtered_data, min_date, max_date],
           outputs = [filtered_data, min_date, max_date])
    def filter_date(filtered_data, min_date, max_date) :
        new_min_date = update_min_date(filtered_data, str_to_timestamp(min_date))
        new_max_date = update_max_date(filtered_data, str_to_timestamp(max_date))

        filtered_data = filtered_data[(filtered_data.ts >= (new_min_date)) & (filtered_data.ts <= (new_max_date))]

        new_max_date = max(new_min_date, new_max_date)
        new_min_date = timestamp_to_str(new_min_date)
        new_max_date = timestamp_to_str(new_max_date)

        return (filtered_data, gr.update(value = new_min_date), gr.update(value = new_max_date))
    

    @filtered_data.change(inputs = [filtered_data], outputs = trajectories_map)
    def display_map(filtered_data) :
        map_visibility = len(filtered_data) > 0
        map_figure = create_map(filtered_data)

        return gr.update(visible = map_visibility, value = map_figure)

    
demo.launch()