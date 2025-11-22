import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os

class SparkParquetDataset(Dataset):
    def __init__(self, root_dir, split='train', action_dim=180, disease_dim=2000):
        pass

    def __len__(self):
        pass

    def __getitem__(self, idx):
        pass

    def collate_fn(batch):
        pass