import torch
from torch.utils.data import DataLoader
import os
import time
import numpy as np

from src.TrainConfig import Config
from src.agent import SRLRNNAgent
from src.dataset_spark import SparkParquetDataset, collate_fn_spark


def train():
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if not os.path.exists(cfg.SAVE_PATH):
        os.makedirs(cfg.SAVE_PATH)
        
    print("Loading Data")
    train_dataset = SparkParquetDataset(
        file_path=cfg.TRAIN_DIRECTORY, 
        action_dim=cfg.ACTION_DIM, 
        disease_dim=cfg.DISEASE_DIM
    )
    val_dataset = SparkParquetDataset(
        file_path=cfg.VAL_DIRECTORY, 
        action_dim=cfg.ACTION_DIM, 
        disease_dim=cfg.DISEASE_DIM
    )

    actual_disease_dim = len(train_dataset.diag_cols) 

    sample_item = train_dataset[0]
    actual_state_dim = sample_item[0].shape[1]

    print(f"Disease Dim: {actual_disease_dim}")
    print(f"State Dim: {actual_state_dim}")
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size = cfg.BATCH_SIZE, 
        shuffle = True, 
        collate_fn = collate_fn_spark,
        num_workers= 0
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size = cfg.BATCH_SIZE, 
        shuffle = False, 
        collate_fn = collate_fn_spark
    )

    print("Initializing SRL-RNN Agent")
    agent = SRLRNNAgent(
        state_dim = actual_state_dim, 
        action_dim =cfg.ACTION_DIM, 
        disease_dim = actual_disease_dim, 
        cfg = cfg
    )
  
    print(f"Starting Training on {device}")
    start_time = time.time()
    
    for epoch in range(cfg.EPOCHS):
        agent.encoder.train()
        agent.actor.train()
        agent.critic.train()
        
        c_loss_sum, a_loss_sum, rl_loss_sum, sl_loss_sum = 0, 0, 0, 0
        num_batches = 0
        
        for batch in train_loader:
            state, diag, action_doc, reward, terminal, lengths = batch
            
            losses = agent.update(state, diag, action_doc, reward, terminal, lengths)
            
            c_loss_sum += losses["loss_critic"]
            a_loss_sum += losses["loss_actor"]
            rl_loss_sum += losses["loss_rl"]
            sl_loss_sum += losses["loss_sl"]
            num_batches += 1
            
        avg_c_loss = c_loss_sum / max(num_batches, 1)
        avg_a_loss = a_loss_sum / max(num_batches, 1)
        avg_rl_loss = rl_loss_sum / max(num_batches, 1)
        avg_sl_loss = sl_loss_sum / max(num_batches, 1)
        
        print(f"\n[Epoch {epoch+1}/{cfg.EPOCHS}] Time: {time.time() - start_time:.2f}s")
        print(f"  CRITIC (MSE): {avg_c_loss:.5f}")
        print(f"  ACTOR (Total): {avg_a_loss:.5f} | RL: {avg_rl_loss:.5f} | SL: {avg_sl_loss:.5f}")
        
        if (epoch + 1) % cfg.VAL_FREQ == 0:
            evaluate_model(agent, val_loader)
            agent.save_checkpoint(os.path.join(cfg.SAVE_PATH, f"srl_rnn_epoch_{epoch+1}.pth"))
            
    print("\nTraining completed.")


def evaluate_model(agent, val_loader):
    agent.encoder.eval()
    agent.actor.eval()
    agent.critic.eval()
    
    total_q_values = []
    
    with torch.no_grad():
        for batch in val_loader:
            state, diag, action_doc, reward, terminal, lengths = batch
            
            state = state.to(agent.device)
            diag = diag.to(agent.device)

            context = agent.encoder(state, diag)
            action_pred = agent.actor(context)

            B, T, _ = state.shape
            mask = torch.arange(T).expand(B, T).to(agent.device) < lengths.unsqueeze(1).to(agent.device)
            mask_flat = mask.view(-1)

            ctx_flat = context.reshape(-1, agent.cfg.HIDDEN_DIM)[mask_flat]
            act_pred_flat = action_pred.reshape(-1, agent.cfg.ACTION_DIM)[mask_flat]

            q_values = agent.critic_tar(ctx_flat, act_pred_flat)
            total_q_values.extend(q_values.cpu().numpy().flatten().tolist())
            
    mean_q = np.mean(total_q_values) if total_q_values else 0
    print(f"  [Validation] Mean Q-Value (Estimated Return): {mean_q:.4f}")


if __name__ == "__main__":
    train()