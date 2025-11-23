import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

class LSTMEncoder(nn.Module):
    def __init__(self, state_dim, disease_dim, hidden_dim=256, disease_embed_dim=64):
        super(LSTMEncoder, self).__init__()
        
        self.disease_projector = nn.Linear(disease_dim, disease_embed_dim)
        
        input_size = state_dim + disease_embed_dim
        self.lstm = nn.LSTM(input_size, hidden_dim, batch_first=True)
        
    def forward(self, state, diagnosis):
        diag_emb = F.relu(self.disease_projector(diagnosis))
        
        T = state.size(1)
        diag_expanded = diag_emb.unsqueeze(1).repeat(1, T, 1)
        
        fused_input = torch.cat([state, diag_expanded], dim=2)
        
        context_seq, _ = self.lstm(fused_input)
        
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