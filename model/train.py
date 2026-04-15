"""
train.py
Training script for the TARP LSTM+TRA mental health risk model.

Loss = CrossEntropy (class-weighted) + λ * TemporalSmoothnessRegularization
     where L_smooth = mean[ (risk_t - risk_{t-1})^2 ]  over all timesteps

Run from project root:
    python -m model.train
"""
import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Allow running as script from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.data_loader import load_sequences, compute_class_weights
from model.embedder import embed_sequences
from model.lstm_model import MentalHealthModel

# ── Hyperparameters ───────────────────────────────────────────────
EPOCHS          = 120
LR              = 2e-3
WEIGHT_DECAY    = 1e-6
SMOOTH_LAMBDA   = 0.005   # weight of temporal smoothness regularization
REG_LAMBDA      = 50.0    # weight of MSE loss for risk trajectory
DEVICE          = 'cuda' if torch.cuda.is_available() else 'cpu'
SAVE_DIR        = os.path.join(os.path.dirname(__file__), 'saved')
BEST_MODEL_PATH = os.path.join(SAVE_DIR, 'best_model.pt')
os.makedirs(SAVE_DIR, exist_ok=True)
# ──────────────────────────────────────────────────────────────────


def temporal_smoothness_loss(risk_trajectory: torch.Tensor) -> torch.Tensor:
    """Penalise abrupt changes in the risk trajectory."""
    diff = risk_trajectory[:, 1:] - risk_trajectory[:, :-1]
    return (diff ** 2).mean()


def regression_loss_fn(risk_trajectory: torch.Tensor, ground_truth: torch.Tensor) -> torch.Tensor:
    """MSE loss between predicted risk [0,1] and normalized ground truth [0,1]."""
    return nn.functional.mse_loss(risk_trajectory, ground_truth / 100.0)


def run_epoch(model, sequences, embeddings, criterion, optimiser=None, training=True):
    model.train(training)
    total_loss, total_ce, total_reg, total_correct, total_samples = 0.0, 0.0, 0.0, 0, 0

    indices = list(range(len(sequences)))
    if training:
        import random; random.shuffle(indices)

    for i in indices:
        seq  = sequences[i]
        embs = embeddings[i]   # (seq_len, 384)

        # Classify the *final* state label (day 25 state)
        target_state = torch.tensor([seq['states'][-1]], dtype=torch.long).to(DEVICE)
        target_scores = torch.tensor(seq['scores'], dtype=torch.float32).unsqueeze(0).to(DEVICE)

        emb_tensor = torch.tensor(embs, dtype=torch.float32).unsqueeze(0).to(DEVICE)  # (1, T, 384)

        logits, risk_traj = model(emb_tensor)  # (1, 4), (1, T)

        ce_loss     = criterion(logits, target_state)
        reg_loss    = regression_loss_fn(risk_traj, target_scores)
        smooth_loss = temporal_smoothness_loss(risk_traj)
        
        loss        = ce_loss + REG_LAMBDA * reg_loss + SMOOTH_LAMBDA * smooth_loss

        if training and optimiser is not None:
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()

        pred = logits.argmax(dim=-1).item()
        total_correct  += int(pred == target_state.item())
        total_loss     += loss.item()
        total_ce       += ce_loss.item()
        total_reg      += reg_loss.item()
        total_samples  += 1

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    avg_ce   = total_ce / total_samples
    avg_reg  = total_reg / total_samples
    return avg_loss, accuracy, avg_ce, avg_reg


def train():
    print(f"[train] Using device: {DEVICE}")

    # ── Data ──────────────────────────────────────────────────────
    train_seqs, val_seqs = load_sequences()
    print(f"[train] Users – train: {len(train_seqs)}, val: {len(val_seqs)}")

    train_embs = embed_sequences(train_seqs, cache_key='train')
    val_embs   = embed_sequences(val_seqs,   cache_key='val')

    class_weights = compute_class_weights(train_seqs)
    cw_tensor     = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    criterion     = nn.CrossEntropyLoss(weight=cw_tensor)

    # ── Model ─────────────────────────────────────────────────────
    model = TARPModel().to(DEVICE)
    optimiser = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=EPOCHS, eta_min=1e-5)

    best_val_acc = -1.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    print(f"\n{'Epoch':>6} {'Train Loss':>12} {'CE':>8} {'Reg':>8} {'Acc':>8} {'Val Loss':>10} {'Val Acc':>10}")
    print("-" * 75)

    for epoch in range(1, EPOCHS + 1):
        t_loss, t_acc, t_ce, t_reg = run_epoch(model, train_seqs, train_embs, criterion, optimiser, training=True)
        v_loss, v_acc, v_ce, v_reg = run_epoch(model, val_seqs,   val_embs,   criterion, training=False)
        scheduler.step()

        history['train_loss'].append(t_loss)
        history['train_acc'].append(t_acc)
        history['val_loss'].append(v_loss)
        history['val_acc'].append(v_acc)

        marker = " ✓" if v_acc > best_val_acc else ""
        print(f"{epoch:>6} {t_loss:>12.4f} {t_ce:>8.4f} {t_reg:>8.4f} {t_acc:>8.4f} {v_loss:>10.4f} {v_acc:>10.4f}{marker}")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': best_val_acc,
                'history': history,
            }, BEST_MODEL_PATH)

    print(f"\n[train] Best val accuracy: {best_val_acc:.4f}")
    print(f"[train] Model saved to: {BEST_MODEL_PATH}")
    return history


if __name__ == '__main__':
    train()
