import os, requests, zipfile, io, tempfile
from tqdm import tqdm
import pandas as pd
from abc import ABC, abstractmethod


class DataLoader(ABC):
    def __init__(self):
        self.__data_dir = None
        self.__dataframe_file_path = None

    def initialize(self, data_dir:str):
        self.__data_dir = data_dir
        self.__dataframe_file_path = os.path.join(self.__data_dir, "all.parquet")


    def load(self):
        if not os.path.exists(self.__dataframe_file_path): 
            print(f"Dataset does not exist. Downloading...")
            self.download(self.__dataframe_file_path )
        return self.__dataframe_file_path

    @abstractmethod
    def download(self, dataframe_file_path): raise NotImplementedError("download method must be implemented!")



## Geolife Dataset Loader ##
class GeolifeDataLoader(DataLoader):
    def __init__(self):
        super().__init__()
        self.__source_path = "https://download.microsoft.com/download/F/4/8/F4894AA5-FDBC-481E-9285-D5F8C4C4F039/Geolife%20Trajectories%201.3.zip"

    def download(self, dataframe_file_path):
        r = requests.get(self.__source_path)
        z = zipfile.ZipFile(io.BytesIO(r.content))
        with tempfile.TemporaryDirectory() as temp_dir:
            z.extractall(temp_dir)
            data_dir = os.path.join(temp_dir, "Geolife Trajectories 1.3", "Data")
            trajectory_filenames = [os.path.join(directory, filename) for directory, subdirectories, filenames in os.walk(data_dir) for filename in filenames if filename.endswith('.plt')]
            trajectories = [self.__get_trajectory(filename) for  filename in tqdm(trajectory_filenames)]
            trajectories_df = pd.concat(trajectories)
            trajectories_df.to_parquet(dataframe_file_path)

    
    def __get_trajectory(self, trajectory_filename:str):
        df = pd.read_csv(trajectory_filename, header=None, skiprows=6, usecols=[0, 1, 5, 6])
        df.columns=['latitude', 'longitude', 'date', 'time']
        print(trajectory_filename)
        uid = trajectory_filename.split('/')[-3]
        tid = f"{trajectory_filename.split('/')[-3]}-{trajectory_filename.split('/')[-1].replace('.plt', '')}"

        df['uid'] = uid
        df['tid'] = tid

        df['datetime'] = pd.to_datetime(df['date'] + ' ' + df['time']) 
        df['ts'] = df['datetime'].astype(int) / 10**9
        df.drop(columns=['date', 'time', 'datetime'], inplace=True)
        df = df[['uid', 'tid', 'ts', 'latitude', 'longitude']]
        df.sort_values(by=['uid', 'tid', 'ts'], inplace=True)
        return df
    

## T-Drive Dataset Loader ##
class TDriveDataLoader(DataLoader):
    def __init__(self):
        super().__init__()
        self.__source_path = "https://my.microsoftpersonalcontent.com/personal/cf159105855090c5/_layouts/15/download.aspx?UniqueId=855090c5-9105-2015-80cf-faa100000000&Translate=false&tempauth=v1e.eyJzaXRlaWQiOiIzZDY2YzU3NC0zNGVmLTRlYmQtYTk1Zi1mNDI3NGRjNTk3YTIiLCJhcHBpZCI6IjAwMDAwMDAwLTAwMDAtMDAwMC0wMDAwLTAwMDA0ODE3MTBhNCIsImF1ZCI6IjAwMDAwMDAzLTAwMDAtMGZmMS1jZTAwLTAwMDAwMDAwMDAwMC9teS5taWNyb3NvZnRwZXJzb25hbGNvbnRlbnQuY29tQDkxODgwNDBkLTZjNjctNGM1Yi1iMTEyLTM2YTMwNGI2NmRhZCIsImV4cCI6IjE3NDI5MzMxOTAifQ.Fne4pl0ljBRZz8cf6HAdBZ6TGFa_fHIlelLugj_Sde5k1vYhXvbSlhBxm4XB16EAoRbibS4Fcr1-PFfUnwLnhH79E0SHCMllPIVOkPY-2FLc9JBtoPTLLdFNd_6Btmz-2wo28SAI3pu1mTli0ixrC7_VUcEYMhYKzFM9AL6HGsdAK51xgP8GNW2oCsnDwatTei6BTHz-QRWAbxdiKc7m0mStE4ai1K4ovWTGdQ0TfRy4AIbKLaJQRBcoJoTjRxwY8iuoE7Dsi-8In-6EAxN5yqZaOLtLqDlmWk-Q2uVJt-EQwKk-YnDZwRMARevv_nIJd20AgZe9Sp7i5xoR3UIdiGRrFNr01YKBPstcfpsORI8n4kAOP5HK60BSizL1YxJ6swHM4uWWuGSX3L3THzHTnA.0bRnYLDrX-GTFCMtZNkeLU5cCGQgj_nsgH9gk7skSOQ&ApiVersion=2.0"

    def download(self, dataframe_file_path):
        r = requests.get(self.__source_path)
        z = zipfile.ZipFile(io.BytesIO(r.content))

        with tempfile.TemporaryDirectory() as temp_dir:
            z.extractall(temp_dir)
            data_dir = os.path.join(temp_dir, "release", "taxi_log_2008_by_id")
            trajectory_filenames = [os.path.join(data_dir,f) for f in os.listdir(data_dir) if os.path.isfile(os.path.join(data_dir, f)) and f.endswith('.txt')]
            
            trajectories = [self.__get_trajectory(filename) for  filename in tqdm(trajectory_filenames)]
            trajectories = [t for t in trajectories if t is not None]

            trajectories_df = pd.concat(trajectories)
            trajectories_df.to_parquet(dataframe_file_path)


    def __get_trajectory(self, trajectory_filename:str):
        try:
            df = pd.read_csv(trajectory_filename)
            df.columns=['uid', 'datetime', 'longitude', 'latitude']
            df['datetime'] = pd.to_datetime(df['datetime'])
            df['tid'] = df['uid'].astype(str) + '-' + df['datetime'].dt.date.astype(str)
            df['ts'] = df['datetime'].astype(int) / 10**9
            df.drop(columns=['datetime'], inplace=True)
            df = df[['uid', 'tid', 'ts', 'latitude', 'longitude']]
            df.sort_values(by=['uid', 'tid', 'ts'], inplace=True)
            return df
        except:
            return None
        
    


