import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os
import glob
import warnings

class SparkParquetDataset(Dataset):
    def __init__(self, file_path, action_dim=180, disease_dim=2000, 
                 ref_diag_cols=None, ref_med_cols=None):
        self.action_dim = action_dim
        self.disease_dim = disease_dim
        
        print(f"Loading data from {file_path}...")
        if not os.path.exists(file_path):
            files = glob.glob(os.path.join(file_path, "part-*.parquet"))
            if not files:
                 raise FileNotFoundError(f"Error: No data files found in '{file_path}'.")
            df = pd.read_parquet(files)
        else:
            df = pd.read_parquet(file_path)

        possible_vitals = ['heart_rate', 'sbp', 'dbp', 'resp_rate', 'temp', 'temperature', 
                           'spo2', 'glucose', 'gcs', 'urine', 'urine_output', 'ph', 'fio2']
        self.vital_cols = [c for c in df.columns if c.lower() in possible_vitals]
        
        known_cols = set(['subject_id', 'hadm_id', 'day_index', 'admittime', 'dischtime', 
                          'gender', 'age', 'religion', 'language', 'marital_status', 'ethnicity', 
                          'in_hospital_death', 'los_hours', 'los_days', 'is_terminal', 'reward', 
                          'rand', 'med_vector', 'diag_vector', 'height_cm', 'weight_kg'])
        known_cols.update(self.vital_cols)
        
        if ref_diag_cols is not None:
            self.diag_cols = ref_diag_cols
        else:
            self.diag_cols = [c for c in df.columns if c not in known_cols and (c.isdigit() or c.startswith('v') or c.startswith('V'))]

        if ref_med_cols is not None:
            self.med_cols = ref_med_cols
        else:
            self.med_cols = [c for c in df.columns if c not in known_cols and c not in self.diag_cols]
        
        print(f"  > Vitals: {len(self.vital_cols)} | Diags: {len(self.diag_cols)} | Meds: {len(self.med_cols)}")

        df = df.sort_values(by=['hadm_id', 'day_index'])
        self.trajectories = []
        grouped = df.groupby('hadm_id')
        
        print(f"Grouping {len(df)} rows into {len(grouped)} sequences...")
        
        for hadm_id, group in grouped:
            static_row = group.iloc[0]

            age = static_row['age']
            gender = 1 if static_row['gender'] == 'F' else 0
            eth = hash(static_row['ethnicity']) % 10
            mar = hash(static_row['marital_status']) % 5
            rel = hash(static_row['religion']) % 10 
            lang = hash(static_row['language']) % 5 
            static_vec = np.array([age, gender, eth, mar, rel, lang], dtype=np.float32)

            diag_vec = static_row.reindex(self.diag_cols).fillna(0).values.astype(np.float32)

            vitals_seq = group.reindex(columns=self.vital_cols).fillna(0).values.astype(np.float32)
            T = len(vitals_seq)

            raw_actions_df = group.reindex(columns=self.med_cols)

            raw_actions_numeric = raw_actions_df.apply(pd.to_numeric, errors='coerce').fillna(0).values

            raw_actions = (raw_actions_numeric > 0).astype(np.float32)

            actions = np.zeros((T, self.action_dim), dtype=np.float32)
            copy_width = min(raw_actions.shape[1], self.action_dim)
            actions[:, :copy_width] = raw_actions[:, :copy_width]

            reward_seq = group['reward'].values.astype(np.float32).reshape(-1, 1)
            term_seq = group['is_terminal'].values.astype(np.float32).reshape(-1, 1)

            static_broad = np.tile(static_vec, (T, 1))
            state_seq = np.concatenate([vitals_seq, static_broad], axis=1)
            
            self.trajectories.append({
                'state': state_seq,
                'diag': diag_vec,
                'action': actions,
                'reward': reward_seq,
                'terminal': term_seq,
                'length': T
            })

    def __len__(self):
        return len(self.trajectories)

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

def collate_fn_spark(batch):
    batch.sort(key=lambda x: x[5], reverse=True)
    states, diags, acts, rews, terms, lens = zip(*batch)
    
    state_pad = torch.nn.utils.rnn.pad_sequence(states, batch_first=True)
    act_pad = torch.nn.utils.rnn.pad_sequence(acts, batch_first=True)
    rew_pad = torch.nn.utils.rnn.pad_sequence(rews, batch_first=True)
    term_pad = torch.nn.utils.rnn.pad_sequence(terms, batch_first=True)
    diag_stack = torch.stack(diags)
    
    return state_pad, diag_stack, act_pad, rew_pad, term_pad, torch.tensor(lens)