# <p style="text-align:center;">👋 **Welcome to the MobiBERT library!** 👋</p>

<br>

**_MobiBERT_** is an ML library that enables the development of **Deep Learning models** to process **Trajectory Data**.  

<br>

The MobiBERT library provides two main features/packages, included in the `mobiBERT` folder:  

- <ins>**The Gradio User Interface:**</ins> A web application implemented in Python, allowing users to visualize trajectories from the T-Drive, Geolife and Gowalla datasets.  
    🢂 This application is useful for getting a first overview of the trajectory data.  
    🢂 It provides several tools to filter and select specific trajectories.  
<br>    

- <ins>**The Model Pipeline:**</ins> A re-implementation of the Hugging Face Pipeline that allows users to implement and train models based on the BERT achitecture (e.g., RoBERTa, DeBERTa, etc.).  
This Pipeline is split into 3 main steps:  
    1) The <ins>creation</ins> of the **Datasets** used to train the tokenizers and the models (the *hf_traj_datasets* package)
    2) The <ins>training</ins> of the **Tokenizers** used to preprocess the datasets (the *traj_tokenizers* package)
    3) The <ins>pre-training</ins> and <ins>fine-tuning</ins> of the **Models** (the *traj_models* package)

<br>

> [!NOTE]
> The `data` package is for internal use only and should not be used directly by library users.

<br><br>


# Prerequisites

### Trajectory datasets

To get trajectory data used by the Gradio UI and the DL models, you must download the following three open-source datasets:
- [T-Drive](https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/)
- [Geolife](https://www.microsoft.com/en-us/download/details.aspx?id=52367)
- [Gowalla](https://snap.stanford.edu/data/loc-gowalla_totalCheckins.txt.gz)

> [!NOTE]
> Click on the dataset names to go to their download pages.

Once downloaded, place them into the datasets storage folder: `mobiBERT/data/data_store/local_data`


### CUDA

Since you will be using the **Transformers** library from Hugging Face to develop your DL models, you must have **CUDA** installed on your PC.  
Please install the [CUDA Toolkit 11.8](https://developer.nvidia.com/cuda-11-8-0-download-archive).  


### Docker

The easiest way to run the Gradio UI is using Docker Compose.  
Then, please install [Docker](https://docs.docker.com/desktop/setup/install/windows-install/) on your PC.

<br><br>

# Getting Started

<br>

*<p style="text-align:center;">How to use the two features (Gradio UI and Model Pipeline) of our library?</p>*

<br>

## Gradio User Interface - Trajectory Visualization

![](assets/images/gradio_ui_screenshot.png)

This web application is implemented in Python using the Gradio library.  

The user can filter the trajectories using several Gradio components:  
- Choose the dataset of trajectories
- Select a list of users
- Filter by date, using either weekdays or a specific date:
-> For weekdays, the user can select one or more days (e.g., Monday, Saturday, etc.)  
-> For a specific date, the user can pick a day on a calendar and specify the number of days to include after that date.
For instance, if the user selects January 1, 2025, and sets a 15-day interval, the filtered trajectories will correspond to those that occured between January 1 and January 16, 2025.
- Filter by minimum number of locations (i.e., trajectories must include at least a certain number of recorded positions)
- Select trajectories that lasted at least n minutes

<br>

<ins>You have two possible ways to use this application:</ins>

### User Mode
If you only want to use the application without modifying the code, you can run it using Docker Compose:

1) Open a terminal and navigate to the root of the project.
2) Run the Docker container:
    ```bash
    docker compose up
    ```
3) Open your browser and go the following address: [localhost](http://localhost:7860)


### Developer Mode
You can also modify the Python code of this Gradio UI, which is located in the `mobiBERT/user_interface` package.  
To do this, you must install the Python libraries required to run the application:  
1) Open a terminal and navigate to the root of the project.
2) Create a Python virtual environment for this project:
    ```bash
    python -m venv env
    ```
3) Activate the virtual environment
    ```bash
    .\env\Scripts\activate
    ```
4) Install the required libraries listed in the `mobiBERT/user_interface/requirements.txt` file:
    ```bash
    pip install -r mobiBERT\user_interface\requirements.txt
    ```
5) Once you are ready to start developing the app, run it manually from the root using the following command:  
    ```bash
    gradio .\mobiBERT\user_interface\UI.py
    ```
6) Open your browser and go the following address: [localhost](http://localhost:7860)

<br>

## Model pipeline ("pipeline" package)

Since the pipeline of our models is divided into 3 main parts: Model datasets, Tokenization and Model training, we have seperated the "pipeline" package into 3 subparts:
- "hf_traj_datasets": Customized Hugging Face datasets "HuggingFaceTrajDataset", adapted for trajectory data and that aim to be used by BERT-like models
- "traj_tokenizers": Re-implementation of the Hugging Face tokenizers "TrajTokenizer" in order to tokenize the trajectory datasets (HuggingFaceTrajDataset).
We assume that the trajectories of these HuggingFaceTrajDataset have previously been transformer into text sequences using 
