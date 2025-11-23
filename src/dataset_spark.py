import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os

class SparkParquetDataset(Dataset):
    def __init__(self, root_dir, split='train', action_dim=180, disease_dim=2000):
        self.action_dim = action_dim
        self.disease_dim = disease_dim
        
        path = os.path.join(root_dir, f"{split}.parquet")
        print(f"Loading {split} data from {path}...")
        
        df = pd.read_parquet(path)
        
        df = df.sort_values(by=['HADM_ID', 'day_index'])
        
        self.trajectories = []
        
        grouped = df.groupby('HADM_ID')
        
        print("Grouping sequences...")
        for hadm_id, group in grouped:
            static_row = group.iloc[0]
            age = static_row['age']
            gender = 1 if static_row['GENDER'] == 'F' else 0
            eth = hash(static_row['ETHNICITY']) % 10
            mar = hash(static_row['MARITAL_STATUS']) % 5
            ins = hash(static_row['INSURANCE']) % 5
            adm = hash(static_row['ADMISSION_TYPE']) % 4
            
            static_vec = np.array([age, gender, eth, mar, ins, adm], dtype=np.float32)
            
            diag_indices = static_row['diag_vector'] if static_row['diag_vector'] is not None else []
            diag_vec = np.zeros(self.disease_dim, dtype=np.float32)
            for idx in diag_indices:
                if idx < self.disease_dim: diag_vec[int(idx)] = 1.0
            
            vital_cols = ['HeartRate', 'SysBP', 'DiasBP', 'RespRate', 'Temp', 
                          'SpO2', 'Glucose', 'GCS', 'Urine', 'pH', 'FiO2']
            vitals_seq = group[vital_cols].fillna(0).values.astype(np.float32)
            T = len(vitals_seq)
            

            med_indices_seq = group['med_vector'].values
            meds_seq = np.zeros((T, self.action_dim), dtype=np.float32)
            for t, indices in enumerate(med_indices_seq):
                if indices is not None:
                    for idx in indices:
                        if idx < self.action_dim: meds_seq[t, int(idx)] = 1.0
            
            reward_seq = group['reward'].values.astype(np.float32).reshape(-1, 1)
            term_seq = group['is_terminal'].values.astype(np.float32).reshape(-1, 1)
            
            static_broad = np.tile(static_vec, (T, 1))
            state_seq = np.concatenate([vitals_seq, static_broad], axis=1)
            
            self.trajectories.append({
                'state': state_seq,
                'diag': diag_vec,
                'action': meds_seq,
                'reward': reward_seq,
                'terminal': term_seq,
                'length': T
            })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        return (
            torch.FloatTensor(traj['state']),
            torch.FloatTensor(traj['diag']),
            torch.FloatTensor(traj['action']),
            torch.FloatTensor(traj['reward']),
            torch.FloatTensor(traj['terminal']),
            traj['length']
        )

    def collate_fn(batch):
        batch.sort(key=lambda x: x[5], reverse=True)
        states, diags, acts, rews, terms, lens = zip(*batch)
        
        state_pad = torch.nn.utils.rnn.pad_sequence(states, batch_first=True)
        act_pad = torch.nn.utils.rnn.pad_sequence(acts, batch_first=True)
        rew_pad = torch.nn.utils.rnn.pad_sequence(rews, batch_first=True)
        term_pad = torch.nn.utils.rnn.pad_sequence(terms, batch_first=True)
        diag_stack = torch.stack(diags)
        
        return state_pad, diag_stack, act_pad, rew_pad, term_pad, torch.tensor(lens)