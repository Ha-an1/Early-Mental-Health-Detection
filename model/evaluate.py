"""
evaluate.py
Loads the best checkpoint and evaluates on the validation set.
Prints a classification report and saves a per-user risk trajectory plot.

Run from project root:
    python -m model.evaluate
"""
import os
import sys
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

# Fix for Windows stdout encoding
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.data_loader import load_sequences
from model.embedder import embed_sequences
from model.lstm_model import MentalHealthModel

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SAVE_DIR = os.path.join(os.path.dirname(__file__), 'saved')
BEST_MODEL_PATH = os.path.join(SAVE_DIR, 'best_model.pt')
PLOTS_DIR = os.path.join(os.path.dirname(__file__), 'plots')
os.makedirs(PLOTS_DIR, exist_ok=True)

STATE_LABELS = ['Low Risk', 'Mild Risk', 'Moderate Risk', 'High Risk']
STATE_COLORS = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c']


def load_model():
    model = MentalHealthModel().to(DEVICE)
    ckpt = torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"[evaluate] Loaded model from epoch {ckpt['epoch']} | val_acc={ckpt['val_acc']:.4f}")
    return model, ckpt


def evaluate():
    if not os.path.exists(BEST_MODEL_PATH):
        print("[evaluate] No saved model found. Run train.py first.")
        return

    model, ckpt = load_model()
    _, val_seqs = load_sequences()
    val_embs = embed_sequences(val_seqs, cache_key='val')

    all_true, all_pred = [], []
    fig_rows  = len(val_seqs)
    fig_cols  = 2
    fig, axes = plt.subplots(fig_rows, fig_cols, figsize=(14, 4 * fig_rows))
    if fig_rows == 1:
        axes = [axes]

    with torch.no_grad():
        for idx, (seq, emb) in enumerate(zip(val_seqs, val_embs)):
            emb_t  = torch.tensor(emb, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            logits, risk_traj = model(emb_t)

            pred_state   = logits.argmax(dim=-1).item()
            true_state   = int(seq['states'][-1])
            risk_np      = risk_traj.squeeze(0).cpu().numpy()   # (T,)
            score_np     = seq['scores']                        # (T,) ground truth

            all_true.append(true_state)
            all_pred.append(pred_state)

            uid  = seq['user_id']
            days = np.arange(1, len(risk_np) + 1)

            # Left: risk trajectory
            ax0 = axes[idx][0]
            ax0.plot(days, risk_np * 100, marker='o', markersize=4,
                     color='#3498db', linewidth=2, label='TRA Risk Score')
            ax0.plot(days, score_np,      marker='s', markersize=4,
                     color='#e74c3c', linestyle='--', linewidth=1.5, label='Ground Truth Score')
            ax0.set_title(f'{uid} – Risk Trajectory', fontsize=11)
            ax0.set_xlabel('Day'); ax0.set_ylabel('Score (0–100)')
            ax0.set_ylim(0, 105); ax0.legend(fontsize=8)
            ax0.grid(alpha=0.3)

            # Right: predicted vs true state bar
            ax1 = axes[idx][1]
            bar_data = [0, 0, 0, 0]
            bar_data[pred_state] = 1
            colors = [STATE_COLORS[i] if bar_data[i] else '#dfe6e9' for i in range(4)]
            bars = ax1.bar(STATE_LABELS, bar_data, color=colors, edgecolor='#2d3436')
            ax1.set_title(
                f'{uid} – Pred: "{STATE_LABELS[pred_state]}" | True: "{STATE_LABELS[true_state]}"'
                f' {"[OK]" if pred_state == true_state else "[X]"}',
                fontsize=10
            )
            ax1.set_ylim(0, 1.3); ax1.set_yticks([])

    plt.tight_layout()
    plot_path = os.path.join(PLOTS_DIR, 'validation_trajectories.png')
    plt.savefig(plot_path, dpi=100, bbox_inches='tight')
    print(f"\n[evaluate] Saved plots to {plot_path}")
    plt.close()

    # Print metrics
    print("\n── Classification Report ──────────────────────────────")
    print(classification_report(
        all_true, all_pred, labels=[0, 1, 2, 3], target_names=STATE_LABELS, zero_division=0
    ))
    print("── Confusion Matrix ───────────────────────────────────")
    print(confusion_matrix(all_true, all_pred))

    # Training history
    if 'history' in ckpt:
        hist = ckpt['history']
        fig2, (ax_l, ax_a) = plt.subplots(1, 2, figsize=(12, 4))
        ax_l.plot(hist['train_loss'], label='Train Loss', color='#3498db')
        ax_l.plot(hist['val_loss'],   label='Val Loss',   color='#e74c3c')
        ax_l.set_title('Loss Curve'); ax_l.set_xlabel('Epoch'); ax_l.legend(); ax_l.grid(alpha=0.3)

        ax_a.plot(hist['train_acc'], label='Train Acc', color='#2ecc71')
        ax_a.plot(hist['val_acc'],   label='Val Acc',   color='#e67e22')
        ax_a.set_title('Accuracy Curve'); ax_a.set_xlabel('Epoch'); ax_a.legend(); ax_a.grid(alpha=0.3)

        fig2.tight_layout()
        loss_path = os.path.join(PLOTS_DIR, 'training_curves.png')
        fig2.savefig(loss_path, dpi=100, bbox_inches='tight')
        print(f"[evaluate] Training curves saved to {loss_path}")
        plt.close()


if __name__ == '__main__':
    evaluate()
