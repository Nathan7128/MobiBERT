# stage2025

## Gradio User Interface : Trajectory Visualization

We developded a Python (Gradio) web application to visualize data trajectories on a Plotly map.  
The trajectories are sourced from both the Geolife and T-Drive datasets.

**Geolife**: [Dataset link](https://www.microsoft.com/en-us/research/publication/geolife-gps-trajectory-dataset-user-guide/)  
**T-Drive**: [Dataset link](https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/)

### 1) Data Specification

This app is highly automated and takes care of data importing.  
The only required action is to put the ".zip" file of the **T-Drive dataset** into the following directory :  
"geo_stage2025/data/data_store/local_data/".

This ".zip" file can be downloaded here : [T-Drive Dataset](https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/).

Additionally, **Geolife dataset importing is fully automated**.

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