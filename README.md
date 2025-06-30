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
