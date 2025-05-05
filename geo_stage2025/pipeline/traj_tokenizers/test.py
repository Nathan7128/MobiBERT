import sys
sys.path.append("geo_stage2025")

import os

from pipeline.hf_datasets.datasets import HuggingFaceDataset, GeolifeHFDataset, GowallaHFDataset

dataset = GeolifeHFDataset()

print(os.path.dirname(GeolifeHFDataset().get_dataset_path()))