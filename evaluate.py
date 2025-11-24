import torch
from torch.utils.data import DataLoader
import numpy as np
import os
from sklearn.metrics import jaccard_score

# Import your project modules
from src.TrainConfig import Config
from src.agent import SRLRNNAgent
from src.dataset_spark import SparkParquetDataset, collate_fn_spark

def evaluate(checkpoint_name=None):
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"--- Setting up Evaluation on {device} ---")

    print("1. Reading Training Data to extract Schema (Columns)...")
    try:
        train_ref_dataset = SparkParquetDataset(
            file_path=cfg.TRAIN_DIRECTORY,
            action_dim=cfg.ACTION_DIM,
            disease_dim=cfg.DISEASE_DIM
        )
    except FileNotFoundError:
        print(f"Error: Training data not found at {cfg.TRAIN_DIRECTORY}. Required for schema alignment.")
        return

    train_diag_cols = train_ref_dataset.diag_cols
    train_med_cols = train_ref_dataset.med_cols
    actual_disease_dim = len(train_diag_cols)
    actual_state_dim = train_ref_dataset[0][0].shape[1]
    
    print(f"   > Schema Locked: {len(train_diag_cols)} Diagnoses, {len(train_med_cols)} Medications.")
    print("2. Loading Test Data (Applying Training Schema)...")
    try:
        test_dataset = SparkParquetDataset(
            file_path=cfg.TEST_DIRECTORY, 
            action_dim=cfg.ACTION_DIM, 
            disease_dim=cfg.DISEASE_DIM,
            # Pass the reference columns here!
            ref_diag_cols=train_diag_cols,
            ref_med_cols=train_med_cols
        )
    except FileNotFoundError:
        print(f"Error: Could not find Test data at {cfg.TEST_DIRECTORY}")
        return
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=cfg.BATCH_SIZE, 
        shuffle=False, 
        collate_fn=collate_fn_spark
    )

    agent = SRLRNNAgent(
        state_dim=actual_state_dim, 
        action_dim=cfg.ACTION_DIM, 
        disease_dim=actual_disease_dim,
        cfg=cfg
    )

    if checkpoint_name is None:
        checkpoints = [f for f in os.listdir(cfg.SAVE_PATH) if f.endswith('.pth')]
        if not checkpoints:
            print("No checkpoints found!")
            return
        checkpoints.sort(key=lambda x: int(x.split('_')[3].split('.')[0]))
        checkpoint_name = checkpoints[-1]
    
    checkpoint_path = os.path.join(cfg.SAVE_PATH, checkpoint_name)
    print(f"Loading checkpoint: {checkpoint_path}")
    
    try:
        agent.load_checkpoint(checkpoint_path)
    except RuntimeError as e:
        print(f"CRITICAL ERROR loading weights: {e}")
        print("This usually means the Disease/Action dimensions in Train vs Test are still mismatched.")
        return
    
    agent.encoder.eval()
    agent.actor.eval()
    agent.critic.eval()

    # 5. Evaluation Loop
    all_jaccard_scores = []
    all_q_values = []
    
    print("Running inference on test set...")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            state, diag, action_doc, reward, terminal, lengths = batch
            
            state = state.to(device)
            diag = diag.to(device)
            
            context = agent.encoder(state, diag)
            action_prob = agent.actor(context)
            q_val = agent.critic(context, action_prob)
            
            B, T, _ = state.shape
            mask = torch.arange(T).expand(B, T).to(device) < lengths.unsqueeze(1).to(device)
            
            valid_probs = action_prob[mask].cpu().numpy()
            valid_docs = action_doc.reshape(-1, cfg.ACTION_DIM)[mask.view(-1)].cpu().numpy()
            valid_qs = q_val[mask].cpu().numpy()
            
            if batch_idx == 0:
                print("\n--- DEBUGGING MODEL OUTPUTS ---")
                print(f"Max Probability: {valid_probs.max():.4f}")
                print(f"Doc Action Sum: {valid_docs.sum()}")
                print("-------------------------------")

            K_drugs = 5 
            valid_preds_topk = np.zeros_like(valid_probs)
            
            top_k_indices = np.argsort(valid_probs, axis=1)[:, -K_drugs:]
            rows = np.arange(valid_probs.shape[0])[:, None]
            valid_preds_topk[rows, top_k_indices] = 1
            
            valid_docs_binary = (valid_docs > 0.5).astype(int)
            
            j_score = jaccard_score(valid_docs_binary, valid_preds_topk, average='samples', zero_division=0)
            all_jaccard_scores.append(j_score)
            all_q_values.extend(valid_qs.flatten().tolist())

    avg_jaccard = np.mean(all_jaccard_scores)
    avg_q_value = np.mean(all_q_values)
    
    print("\n" + "="*30)
    print(f"FINAL RESULTS (Checkpoint: {checkpoint_name})")
    print("="*30)
    print(f"Test Jaccard Score (Top-{K_drugs}): {avg_jaccard:.4f}")
    print(f"Mean Estimated Return (Q):   {avg_q_value:.4f}")
    print("="*30)

if __name__ == "__main__":
    evaluate()