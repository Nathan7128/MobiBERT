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
    data = gr.State(pd.DataFrame())


    with gr.Sidebar() :
        gr.Markdown(value = "<div style='text-align: center; font-size: 20px;'>Filters</div>")

        dataset_type = gr.Radio(choices = datasets_dictionnary.keys(), label = "Dataset")

        user_ids_list = gr.Dropdown(visible = False, multiselect = True)

        min_date = gr.DateTime(value = timestamp_to_str(geolife_df.ts.min()))

        max_date = gr.DateTime(value = timestamp_to_str(geolife_df.ts.max()))

    
    @dataset_type.change(inputs = dataset_type, outputs = [data, user_ids_list])
    def switch_data_type(dataset_type) :
        dataframe = tdrive_df if dataset_type == "T-Drive" else geolife_df

        unique_user_ids_list = dataframe.uid.unique().tolist()

        return dataframe, gr.Dropdown(choices = unique_user_ids_list, value = [], visible = True, interactive = True)
    
    @user_ids_list.change(inputs = [data, user_ids_list, min_date, max_date], outputs = [data, min_date, max_date])
    def filter_user_ids(dataframe, user_ids, min_date, max_date) :
        dataframe = dataframe[dataframe.uid.isin(user_ids)]

        min_possible_date = dataframe.ts.min()
        max_possible_date = dataframe.ts.max()

        new_min_date = max(min_date, min_possible_date)
        new_max_date = min(max_date, max_possible_date)

        visibility_dates = len(dataframe) > 0

        return (dataframe, gr.DateTime(visible = visibility_dates, value = new_min_date),
                gr.DateTime(visible = visibility_dates, value = new_max_date))

    
demo.launch()