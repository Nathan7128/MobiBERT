# Docs Gradio : https://www.gradio.app/docs/gradio/interface
# Gradio quickstart : https://www.gradio.app/guides/quickstart


# Importing libraries
import gradio as gr
import pandas as pd
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px

import sys
import os
# Adding packages path
sys.path.append(os.path.abspath(os.getcwd()))

from geo_stage2025.data.datasets.dataloaders import GeolifeDataLoader
from geo_stage2025.data.datasets.dataset import Dataset



# Importing data
geolife_dataset = Dataset(name='geolife', dataloader=GeolifeDataLoader())
geolife_df = geolife_dataset.get_dataframe()

unique_user_ids = geolife_df.uid.unique().tolist() # List of all (unique) user ids



# Event listener functions
def data_filterer(min_date : str, max_date : str, user_ids_list : list[str]) :
    max_date = max(min_date, max_date)
    min_date_dt = datetime.strptime(min_date, "%Y-%m-%d %H:%M:%S")
    max_date_dt = datetime.strptime(max_date, "%Y-%m-%d %H:%M:%S")

    min_timestamp = min_date_dt.timestamp()
    max_timestamp = max_date_dt.timestamp()

    data = geolife_df[(geolife_df.uid.isin(user_ids_list)) & (geolife_df.ts >= min_timestamp) & (geolife_df.ts <= max_timestamp)]


    # Dynamic definition of components
    user_ids_choice = gr.Dropdown(label = "Select user ids", choices = unique_user_ids, value = user_ids_list, multiselect = True)
    date_choice_visibily = len(data) > 0



    min_date_data = max(min_timestamp, data.ts.min())
    min_date_data = str(datetime.fromtimestamp(min_date_data))

    min_date_choice = gr.DateTime(label = "Select minimum date", value = min_date_data, type = "string", interactive = True, visible = date_choice_visibily)


    max_date_data = min(max_timestamp, data.ts.max())
    max_date_data = str(datetime.fromtimestamp(max_date_data))
    max_date_choice = gr.DateTime(label = "Select maximum date", value = max_date_data, type = "string", interactive = True, visible = date_choice_visibily)


    return data, user_ids_choice, min_date_choice, max_date_choice


def display_map(data : pd.DataFrame) :
    if len(data) == 0 :
        return gr.Plot(visible = False)

    else :
        fig = px.line_map(data, lat = "latitude", lon = "longitude", color = "uid", line_group = "tid", height = 800,
                    map_style = "open-street-map", title = "Map of the trajectories from the Geolife dataset")
        fig.update_traces(line = {"width" : 2.5})
        fig.update_layout(margin = {"b" : 0, "r" : 0, "t" : 10, "l" : 0}, title = {"x" : 0.5, "font" : {"color" : "black"}},
                        showlegend = True)
        
        return gr.Plot(fig, visible = True)



# Block implementation
with gr.Blocks() as demo :
    # Session state objects
    data = gr.State(pd.DataFrame())


    with gr.Row():
        # Choice of user id
        with gr.Column(scale = 3):
            user_ids_choice = gr.Dropdown(label = "Select user ids", choices = unique_user_ids, multiselect = True)
            all_user_ids_choice = gr.Button(value = "Select all user ids")


        # Choice of minimum and maximum date
        with gr.Column(scale = 1):
            min_date_data = str(datetime.fromtimestamp(geolife_df.ts.min()))
            min_date_choice = gr.DateTime(label = "Select minimum date", value = min_date_data, type = "string", interactive = True, visible = False)

            max_date_data = str(datetime.fromtimestamp(geolife_df.ts.max()))
            max_date_choice = gr.DateTime(label = "Select maximum date", value = max_date_data, type = "string", interactive = True, visible = False)


    map_plot = gr.Plot(visible = False)

    gr.on(triggers = [min_date_choice.change, max_date_choice.change, user_ids_choice.change], fn = data_filterer,
          inputs = [min_date_choice, max_date_choice, user_ids_choice], outputs = [data, user_ids_choice, min_date_choice, max_date_choice])
    
    all_user_ids_choice.click(lambda : unique_user_ids, outputs = user_ids_choice)

    data.change(fn = display_map, inputs = [data], outputs = [map_plot])


demo.launch()