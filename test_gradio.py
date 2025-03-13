import gradio as gr
import pandas as pd

geolife_dataset = pd.read_csv("geolife_dataset.csv")

import gradio as gr

# def greet(name, intensity):
#     return "Hello, " + name + "!" * int(intensity)

# demo = gr.Interface(
#     fn=greet,
#     inputs=["text", "slider"],
#     outputs=["text"],
# )


def selectDate(date1) :
    return date1

dropdown = gr.Interface(
    fn = selectDate,
    inputs = [gr.Dropdown(geolife_dataset.Date.tolist())],
    outputs = ["text"],
)

dropdown.launch()