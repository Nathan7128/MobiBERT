# <p style="text-align:center;">👋 **Welcome to the MobiBERT library!** 👋</p>

<br>

**_MobiBERT_** is an ML library that enables the development of **Deep Learning models** to process **Trajectory Data**.  

<br>

The MobiBERT library provides two main features/packages:  

- <ins>**The Gradio User Interface:**</ins> A web application implemented in Python, allowing users to visualize trajectories from the T-Drive, Geolife and Gowalla datasets.  
    🢂 This application is useful for getting a first overview of the trajectory data.
    🢂 It provides several tools to filter and select specific trajectories.  
<br>    

- <ins>**The Model Pipeline:**</ins> A re-implementation of the Hugging Face Pipeline that allows users to implement and train models based on the BERT achitecture (e.g., RoBERTa, DeBERTa, etc.).  
This Pipeline is split into 3 main steps:  
    1) The <ins>creation</ins> of the **Datasets** used to train the tokenizers and the models (the *hf_traj_datasets* package)
    2) The <ins>training</ins> of the **Tokenizers** used to preprocess the datasets (the *traj_tokenizers* package)
    3) The <ins>pre-training</ins> and <ins>fine-tuning</ins> of the **Models** (the *traj_models* package)
    
<br><br>



# Prerequisites

### Trajectory datasets

To get trajectory data and train the DL models, you must download the 3 following open-sources datasets :
- [T-Drive](https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/)
- [Geolife]()
- [Gowalla]()

> [!NOTE]
> Click on the dataset's names to go to the downloading page.

### Cuda

### Docker

### 

## Gradio User Interface : Trajectory Visualization

We developded a Python (Gradio) web application to visualize data trajectories on a Plotly map.  
The trajectories are sourced from both the Geolife and T-Drive datasets.

### 1) Data Specification

This app is highly automated and takes care of data importing.  
The only required action is to put the ".zip" files of the **T-Drive and Geolife dataset** into the following directory :  
"geo_stage2025/data/data_store/local_data/".

This ".zip" files can be downloaded here :  
[T-Drive Dataset](https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/).
[Geolife Dataset](https://www.microsoft.com/en-us/research/publication/geolife-gps-trajectory-dataset-user-guide/)  

### 2) Docker container

To use the Gradio app without modifying the code, you can use Docker and build our Docker image :

1) Open a terminal (e.g., in VS Code) and navigate to the root of the repository.
2) Build the Docker image : "docker build -t gradio-app ."
3) Run the container : "docker run -p 7860:7860 gradio-app"
4) Go to this adress : http://localhost:7860

### 3) App specification

The goal of this app is to take a snapshot of trajectory data.  
The main element of this user interface is the Plotly map, which contains trajectories from the Geolife and T-Drive datasets.  

The user can filter these trajectories using several Gradio components :  
- Choose the dataset of trajectories
- Select a list of users
- Choose to study trajectories that occured on specific weekdays or a precise date  
-> For weekdays, the user can select one or more days (e.g., Monday, Saturday, etc.)  
-> For a precise date, the user can pick a day on a calendar and specify an interval of days to study after this date.  
For instance, if the user selects January 1, 2025, and chooses a 15-day interval, then the filtered trajectories will correspond to those that occured between January 1, 2025 and January 16, 2025.
- Filter trajectories based on a minimum number of locations (trajectories must include at least a certain number of positions)
- Select the trajectories that lasted at least **n** minutes.
=======
# [Name of the libabry]

## About the project

[Name of the libabry] is a Python library for the application of Machine Learning on trajectory data.

[paragraph to introduce the principles and benefits of the application of Deep Learning for trajectory data processing]

**Thanks to this library, you are able to:**
- Visualize trajectory from open-source datasets (Geolife, T-Drive, Gowalla, etc.) using the Gradio User Interface package

[App screenshot]

- Create and use Deep Learning models based on BERT architecture, and aiming to process trajectory data

### The Gradio User Interface

### The model pipeline (Pipeline package)

## Getting started

### Prerequisites

### Installation

## Usage

### Gradio User Interface ("user_interface" package)

### Model pipeline ("pipeline" package)

Since the pipeline of our models is divided into 3 main parts: Model datasets, Tokenization and Model training, we have seperated the "pipeline" package into 3 subparts:
- "hf_traj_datasets": Customized Hugging Face datasets "HuggingFaceTrajDataset", adapted for trajectory data and that aim to be used by BERT-like models
- "traj_tokenizers": Re-implementation of the Hugging Face tokenizers "TrajTokenizer" in order to tokenize the trajectory datasets (HuggingFaceTrajDataset).
We assume that the trajectories of these HuggingFaceTrajDataset have previously been transformer into text sequences using 




1) Présentation de l'app (courte phrase)
2) Getting started : Télechargement des datasets, outils requis (docker, cuda, etc.)
3) Utilisation de l'application
4) Utilisation de la pipeline des modèles