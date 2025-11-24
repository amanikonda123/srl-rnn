import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from copy import deepcopy
from .models import LSTMEncoder, Actor, Critic

class SRLRNNAgent:
    def __init__(self, state_dim, action_dim, disease_dim, cfg):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.encoder = LSTMEncoder(state_dim, disease_dim, cfg.HIDDEN_DIM, cfg.EMBED_DIM, cfg.ATTENTION_HEADS).to(self.device)
    
        self.actor = Actor(cfg.HIDDEN_DIM, action_dim, cfg.HIDDEN_DIM).to(self.device)
        self.critic = Critic(cfg.HIDDEN_DIM, action_dim, cfg.HIDDEN_DIM).to(self.device)
        
        self.encoder_tar = deepcopy(self.encoder)
        self.actor_tar = deepcopy(self.actor)
        self.critic_tar = deepcopy(self.critic)
        
        for p in self.encoder_tar.parameters(): p.requires_grad = False
        for p in self.actor_tar.parameters(): p.requires_grad = False
        for p in self.critic_tar.parameters(): p.requires_grad = False

        self.actor_opt = optim.Adam(
            list(self.encoder.parameters()) + list(self.actor.parameters()), 
            lr=cfg.LR_ACTOR
        )
        
        self.critic_opt = optim.Adam(
            list(self.encoder.parameters()) + list(self.critic.parameters()), 
            lr=cfg.LR_CRITIC
        )
        
        self.sl_loss_fn = nn.BCELoss()
        self.critic_loss_fn = nn.MSELoss()

    def update(self, state, diag, action_doc, reward, terminal, lengths):
        state = state.to(self.device)
        diag = diag.to(self.device)
        action_doc = action_doc.to(self.device) 
        reward = reward.to(self.device)
        terminal = terminal.to(self.device)
        
        B, T, _ = state.shape
        mask = torch.arange(T).expand(B, T).to(self.device) < lengths.unsqueeze(1).to(self.device)
        mask_flat = mask.view(-1)

        act_doc_flat = action_doc.reshape(-1, self.actor.out.out_features)[mask_flat]
        rew_flat = reward.reshape(-1, 1)[mask_flat]
        term_flat = terminal.reshape(-1, 1)[mask_flat]

        context = self.encoder(state, diag)
        ctx_flat = context.reshape(-1, self.cfg.HIDDEN_DIM)[mask_flat]

        with torch.no_grad():
            context_tar = self.encoder_tar(state, diag)
            padded_tar = torch.cat([context_tar, torch.zeros(B, 1, self.cfg.HIDDEN_DIM).to(self.device)], dim=1)
            ctx_next = padded_tar[:, 1:, :] 
            ctx_next_flat = ctx_next.contiguous().reshape(-1, self.cfg.HIDDEN_DIM)[mask_flat]

            next_action_tar = self.actor_tar(ctx_next_flat)
            target_q_next = self.critic_tar(ctx_next_flat, next_action_tar)
            
            y = rew_flat + (1.0 - term_flat) * self.cfg.GAMMA * target_q_next
            
            # Clipping target Q-values to stabilize training
            # Also implemented in the research paper
            y = torch.clamp(y, min=-15.0, max=15.0)

        current_q = self.critic(ctx_flat, act_doc_flat)
        critic_loss = self.critic_loss_fn(current_q, y)
        
        self.critic_opt.zero_grad()
        critic_loss.backward() 
        
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), max_norm=1.0)
        
        self.critic_opt.step() 
        
        context_new = self.encoder(state, diag)
        ctx_flat_new = context_new.reshape(-1, self.cfg.HIDDEN_DIM)[mask_flat]

        for p in self.critic.parameters(): p.requires_grad = False
        

        pred_action = self.actor(ctx_flat_new)
        
        rl_val = self.critic(ctx_flat_new, pred_action)
        rl_loss = -rl_val.mean()
        
        sl_loss = self.sl_loss_fn(pred_action, act_doc_flat)
        
        total_actor_loss = (1.0 - self.cfg.EPSILON) * rl_loss + self.cfg.EPSILON * sl_loss
        
        self.actor_opt.zero_grad()
        total_actor_loss.backward()
        
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), max_norm=1.0)
        
        self.actor_opt.step()

        for p in self.critic.parameters(): p.requires_grad = True
        
        self._soft_update(self.encoder, self.encoder_tar)
        self._soft_update(self.actor, self.actor_tar)
        self._soft_update(self.critic, self.critic_tar)
        
        return {
            "loss_critic": critic_loss.item(),
            "loss_actor": total_actor_loss.item(),
            "loss_rl": rl_loss.item(),
            "loss_sl": sl_loss.item(),
            "mean_q": current_q.mean().item()
        }

    def _soft_update(self, local_model, target_model):
        tau = self.cfg.TAU
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)

    def save_checkpoint(self, filepath):
        checkpoint = {
            'encoder': self.encoder.state_dict(),
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict()
        }
        torch.save(checkpoint, filepath)
        
    def load_checkpoint(self, filepath):
        checkpoint = torch.load(filepath)
        self.encoder.load_state_dict(checkpoint['encoder'])
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])