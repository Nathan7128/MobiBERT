import os
from tqdm import tqdm

import requests
import zipfile

import pandas as pd
import concurrent.futures
import geohash2
from datasets import Dataset

# URL of the Geolife dataset
url = "https://download.microsoft.com/download/F/4/8/F4894AA5-FDBC-481E-9285-D5F8C4C4F039/Geolife%20Trajectories%201.3.zip"
output_dir = "../raw_data/geolife_dataset"
zip_path = "../raw_data/geolife_dataset.zip"
geolife_path = os.path.join(output_dir, 'Geolife Trajectories 1.3', 'Data')


geolife_df_mp = pd.read_parquet("./data/geolife_dataset.parquet")

# round timestamp to the nearest 2 mns
geolife_df_mp['timestamp'] = (geolife_df_mp['timestamp'] // 120).astype('int64') * 120
# average the latitude and longitude for each timestamp
geolife_df_mp = geolife_df_mp.groupby(['user_id', 'timestamp']).agg({'latitude': 'mean', 'longitude': 'mean'}).reset_index()


geolife_df_mp['geohash'] = geolife_df_mp.apply(lambda x: geohash2.encode(x['latitude'], x['longitude'], precision=8), axis=1)

# subsample users
user_ids = geolife_df_mp['user_id'].unique()
user_ids = user_ids #[:10]
geolife_df_mp_small = geolife_df_mp[geolife_df_mp['user_id'].isin(user_ids)]

# keep only user_id, timestamp, geohash
geolife_df_mp_small = geolife_df_mp_small[['user_id', 'timestamp', 'geohash']]

def create_sequences(df, temporal_window=3*60*60, temporal_lag=20*60):
    sequences = []
    
    def process_group(user_id, group):
        group = group.sort_values('timestamp')
        min_timestamp = group['timestamp'].min()
        max_timestamp = group['timestamp'].max()
        user_sequences = []
        for start in range(min_timestamp, max_timestamp - temporal_window, temporal_lag):
            end = start + temporal_window
            sequence = group[(group['timestamp'] >= start) & (group['timestamp'] < end)]
            user_sequences.append((user_id, sequence))
        return user_sequences
    
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = {executor.submit(process_group, user_id, group): user_id for user_id, group in df.groupby('user_id')}
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Creating sequences"):
            sequences.extend(future.result())
    
    return sequences


# Create sequences from the dataframe
sequences = create_sequences(geolife_df_mp_small)
for user_id, sequence in sequences: 
    sequence.drop('user_id', axis=1, inplace=True)
    sequence.reset_index(drop=True)

sequences = [sequence for sequence in sequences if len(sequence[1]) > 0]

data = [{'label': sequence[0], 'text': " ".join(sequence[1]['geohash'].to_list()), 'timestamps': sequence[1]['timestamp'].to_list()} for sequence in sequences]

#seq_geohashs_strs = [" ".join(g) for g in seq_geohashs]
dataset = Dataset.from_pandas(pd.DataFrame(data))

# Save the dataset to disk
dataset.save_to_disk('data_hf')
 