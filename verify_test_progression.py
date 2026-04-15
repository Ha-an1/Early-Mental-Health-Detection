"""
verify_test_progression.py
Loads test.csv, runs the trained model on its text entries, and prints the predicted risk progression.
"""
import os
import sys
import torch
import pandas as pd
import numpy as np

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.lstm_model import MentalHealthModel
from model.embedder import embed_texts

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL_PATH = os.path.join('model', 'saved', 'best_model.pt')
TEST_CSV = 'test.csv'

def verify():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return

    # Load test data
    df = pd.read_csv(TEST_CSV)
    texts = df['text'].tolist()
    true_scores = df['score'].tolist()
    true_states = df['state'].tolist()

    # Load model
    model = MentalHealthModel().to(DEVICE)
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Embed and predict
    embs = embed_texts(texts)
    emb_t = torch.tensor(embs, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits, risk_traj = model(emb_t)

    pred_state = logits.argmax(dim=-1).item()
    pred_risk = (risk_traj.squeeze(0).cpu().numpy() * 100).tolist()

    print(f"\nVerification Results (Final State: {pred_state} | True: {true_states[-1]})")
    print(f"{'Day':>4} | {'True Score':>10} | {'Pred Risk':>10} | {'Difference':>10}")
    print("-" * 45)

    for i in range(len(texts)):
        diff = pred_risk[i] - true_scores[i]
        print(f"{i+1:>4} | {true_scores[i]:>10.2f} | {pred_risk[i]:>10.2f} | {diff:>10.2f}")

    print("\n[verify] Summary:")
    print(f"Initial Predicted Risk: {pred_risk[0]:.2f}")
    print(f"Final Predicted Risk:   {pred_risk[-1]:.2f}")
    if pred_risk[-1] > pred_risk[0] + 20:
        print("PASS: Model shows significant risk progression.")
    else:
        print("FAIL: Model risk progression is insufficient.")

if __name__ == '__main__':
    verify()
