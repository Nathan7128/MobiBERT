# Docs Gradio : https://www.gradio.app/docs/gradio/interface
# Gradio quickstart : https://www.gradio.app/guides/quickstart

# Importing libraries
import gradio as gr
import pandas as pd
from datetime import datetime
import sys
import os

# Add the root directory of the project to the Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(root_dir)

from data.datasets.dataloaders import GeolifeDataLoader
from data.datasets.dataset import Dataset
from data.preprocessors.filterers import Filterer, TemporalIntervalFilter, UserIdsFilter


# Dictionary that contains DataFrame filters
dict_filters = {}


# Importing data
geolife_dataset = Dataset(name='geolife', dataloader=GeolifeDataLoader())
geolife_df = geolife_dataset.get_dataframe()


# Event functions


# Block implementation
with gr.Blocks() as demo :
    # Event functions


    # Components
    with gr.Row() :
        # Choice of minimum and maximum date
        with gr.Column() :
            min_date_data = str(datetime.fromtimestamp(geolife_df.ts.min()))
            min_date_choice = gr.DateTime(label = "Select minimum date", value = min_date_data, type = "string", interactive = True)

            max_date_data = str(datetime.fromtimestamp(geolife_df.ts.max()))
            max_date_choice = gr.DateTime(label = "Select maximum date", value = max_date_data, type = "string", interactive = True)


            # Choice of user Ids
        with gr.Column() :
            user_Ids_choice = gr.Dropdown(label = "Select user Ids", choices = geolife_df.uid.unique().tolist(), multiselect = True)
            all_user_Ids_choice = gr.Button(value = "Select all user Ids")

        



# Launch of the application
demo.launch()