"""
data_loader.py
Loads cleaned_dataset_v2.csv and prepares per-user temporal sequences for training.
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'cleaned_dataset_v2.csv')


def load_sequences(csv_path: str = DATA_PATH, val_ratio: float = 0.2, seed: int = 42):
    """
    Returns:
        train_sequences, val_sequences  – each is a list of dicts:
            {
              'user_id': str,
              'texts':   list[str],    # 25 diary entries in order
              'scores':  np.ndarray,   # shape (25,) continuous 0-100
              'states':  np.ndarray,   # shape (25,) int 0-3
            }
    """
    df = pd.read_csv(csv_path)

    # Ensure correct types
    df['score'] = df['score'].astype(float)
    df['state'] = df['state'].astype(int)
    df['day']   = df['day'].astype(int)

    # Group by user and sort by day
    sequences = []
    for uid, group in df.groupby('user_id'):
        group = group.sort_values('day').reset_index(drop=True)
        sequences.append({
            'user_id': uid,
            'texts':   group['text'].tolist(),
            'scores':  group['score'].values.astype(np.float32),
            'states':  group['state'].values.astype(np.int64),
        })

    # Random 80/20 split at the user level
    train_seqs, val_seqs = train_test_split(
        sequences, test_size=val_ratio, random_state=seed, shuffle=True
    )
    return train_seqs, val_seqs


def compute_class_weights(sequences):
    """
    Compute inverse-frequency class weights for weighted cross-entropy.
    Returns a np.ndarray of shape (4,).
    """
    all_states = np.concatenate([s['states'] for s in sequences])
    counts = np.bincount(all_states, minlength=4).astype(float)
    # Avoid division by zero
    counts = np.where(counts == 0, 1, counts)
    weights = counts.sum() / (4 * counts)
    return weights.astype(np.float32)


if __name__ == '__main__':
    train, val = load_sequences()
    print(f"Train users: {len(train)}, Val users: {len(val)}")
    print("Sample entry:", train[0]['user_id'], "| days:", len(train[0]['texts']))
    print("Class weights:", compute_class_weights(train))
