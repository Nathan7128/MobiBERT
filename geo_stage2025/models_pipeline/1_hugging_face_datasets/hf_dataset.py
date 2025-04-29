"""
This code enables to create Hugging Face datasets from both the Geolife and T-Drive datasets
"""


#----------------------------------------------------- Importing libraries -------------------------------------------------------------------------------------------------------------------

import sys
import os
sys.path.append("geo_stage2025")

from tqdm import tqdm
import pandas as pd
import concurrent.futures
import geohash2

# Hugging Face libraries
from datasets import Dataset as Dataset_hf

# Adding the packages of our library
from data.datasets.dataloaders import GeolifeDataLoader, TDriveDataLoader, GowallaDataLoader
from data.datasets.dataset import Dataset as dataset_loader



#----------------------------------------------------- Loading Data -------------------------------------------------------------------------------------------------------------------

datasets_params = {
    "geolife" : {
        "dataloader" : dataset_loader(name='geolife', dataloader = GeolifeDataLoader()),
        "round_timestamp" : 120,
        "temporal_window" : 3*60*60,
        "temporal_lag" : 20*60
    },
    "tdrive" : {
        "dataloader" : dataset_loader(name='tdrive', dataloader = TDriveDataLoader()),
        "round_timestamp" : 120,
        "temporal_window" : 3*60*60,
        "temporal_lag" : 20*60
    },
    "gowalla" : {
        "dataloader" : dataset_loader(name = "gowalla", dataloader = GowallaDataLoader()),
        "round_timestamp" : 120,
        "temporal_window" : 3*60*60,
        "temporal_lag" : 20*60
    }
}

dataset_type = ""

while dataset_type not in list(datasets_params.keys()) :
    dataset_type = input(f"Please enter a dataset name from the following list : {list(datasets_params.keys())} :\n")

params = datasets_params[dataset_type]

dataset_df = params["dataloader"].get_dataframe()



#----------------------------------------------------- Processing Data -------------------------------------------------------------------------------------------------------------------

# Round timestamp to the nearest 2 mns
round_timestamp = params["round_timestamp"]
dataset_df['ts'] = (dataset_df['ts'] // round_timestamp).astype('int64') * round_timestamp

# Average the latitude and longitude for each timestamp
dataset_df = dataset_df.groupby(['uid', 'ts']).agg({'latitude': 'mean', 'longitude': 'mean'}).reset_index()

# Encoding trajectories using GeoHash (geohash2 library)
dataset_df['geohash'] = dataset_df.apply(lambda x: geohash2.encode(x['latitude'], x['longitude'], precision=8), axis=1)



#---------------------------------------------- Creating Sequences For Model Training -------------------------------------------------------------------------------------------------------------------

def create_sequences(df, temporal_window = params["temporal_window"], temporal_lag = params["temporal_lag"]):
    sequences = []
    
    def process_group(user_id, group):
        group = group.sort_values('ts')
        min_timestamp = group['ts'].min()
        max_timestamp = group['ts'].max()
        user_sequences = []
        for start in range(min_timestamp, max_timestamp - temporal_window, temporal_lag):
            end = start + temporal_window
            sequence = group[(group['ts'] >= start) & (group['ts'] < end)]
            user_sequences.append((user_id, sequence))
        return user_sequences
    
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = {executor.submit(process_group, user_id, group): user_id for user_id, group in df.groupby('uid')}
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Creating sequences"):
            sequences.extend(future.result())
    
    return sequences

# Create sequences from the dataframe
sequences = create_sequences(dataset_df)
for user_id, sequence in sequences: 
    sequence.drop('uid', axis=1, inplace=True)
    sequence.reset_index(drop=True)

# Elimination of empty sequences
sequences = [sequence for sequence in sequences if len(sequence[1]) > 0]



#----------------------------------------------------- Final Dataset -------------------------------------------------------------------------------------------------------------------

data = [{'label': sequence[0], 'text': " ".join(sequence[1]['geohash'].to_list()), 'timestamps': sequence[1]['ts'].to_list()} for sequence in sequences]
data = pd.DataFrame(data)

# Hugging Face dataset
dataset = Dataset_hf.from_pandas(data)

# Save the dataset to disk
sep = os.sep
dataset.save_to_disk(f'geo_stage2025{sep}models_pipeline{sep}1_hugging_face_datasets{sep}data{sep}{dataset_type}')