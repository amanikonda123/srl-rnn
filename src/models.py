import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TransformerEncoder(nn.Module):
    def __init__(self, state_dim, disease_dim, hidden_dim=256, disease_embed_dim=64, 
                 nhead=4, num_layers=2, dropout=0.1):
        super(TransformerEncoder, self).__init__()
        
        self.hidden_dim = hidden_dim

        self.disease_projector = nn.Linear(disease_dim, disease_embed_dim)
        input_feat_dim = state_dim + disease_embed_dim
        self.input_embedding = nn.Linear(input_feat_dim, hidden_dim)

        self.pos_encoder = PositionalEncoding(hidden_dim)
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=nhead, 
            dim_feedforward=hidden_dim * 4, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
    def forward(self, state, diagnosis):
        diag_emb = F.relu(self.disease_projector(diagnosis))
        
        T = state.size(1)
        diag_expanded = diag_emb.unsqueeze(1).repeat(1, T, 1)
        
        fused_input = torch.cat([state, diag_expanded], dim=2)
        
        x = F.relu(self.input_embedding(fused_input))
        x = self.pos_encoder(x)
        context_seq = self.transformer_encoder(x)
        
        return context_seq

class Actor(nn.Module):
    def __init__(self, context_dim, action_dim, hidden_dim=128):
        super(Actor, self).__init__()
        
        self.fc1 = nn.Linear(context_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, context):
        x = F.relu(self.fc1(context))
        x = F.relu(self.fc2(x))
        
        return torch.sigmoid(self.out(x))

class Critic(nn.Module):
    def __init__(self, context_dim, action_dim, hidden_dim=128):
        super(Critic, self).__init__()
        
        self.fc1 = nn.Linear(context_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        self.out = nn.Linear(hidden_dim, 1)
        
    def forward(self, context, action):
        x = torch.cat([context, action], dim=-1)
        
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        return self.out(x)