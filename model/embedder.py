"""
embedder.py
Converts diary text entries into dense semantic vectors (384-dim) using
sentence-transformers all-MiniLM-L6-v2.

Embeddings for all sequences are cached to model/cache/embeddings.npy
so subsequent runs load instantly.
"""
import os
import hashlib
import numpy as np

CACHE_DIR = os.path.join(os.path.dirname(__file__), 'cache')
os.makedirs(CACHE_DIR, exist_ok=True)

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer('all-MiniLM-L6-v2')
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Embed a list of strings.
    Returns: np.ndarray of shape (len(texts), 384)
    """
    model = _get_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.astype(np.float32)


def embed_sequences(sequences: list[dict], cache_key: str = 'default') -> list[np.ndarray]:
    """
    Embed all sequences, using disk cache if available.

    Args:
        sequences: list of dicts with 'texts' key
        cache_key: 'train' or 'val' to keep caches separate

    Returns:
        List of np.ndarray, each of shape (seq_len, 384)
    """
    cache_path = os.path.join(CACHE_DIR, f'embeddings_{cache_key}.npy')
    meta_path  = os.path.join(CACHE_DIR, f'embeddings_{cache_key}.hash')

    # Build a hash of all texts to detect changes
    all_texts = [t for seq in sequences for t in seq['texts']]
    content_hash = hashlib.md5(' '.join(all_texts).encode()).hexdigest()

    # Load from cache if hash matches
    if os.path.exists(cache_path) and os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            cached_hash = f.read().strip()
        if cached_hash == content_hash:
            flat = np.load(cache_path)
            # Reconstruct per-sequence arrays
            lengths = [len(seq['texts']) for seq in sequences]
            result, idx = [], 0
            for l in lengths:
                result.append(flat[idx:idx+l])
                idx += l
            print(f"[embedder] Loaded {cache_key} embeddings from cache.")
            return result

    # Compute embeddings
    print(f"[embedder] Computing {cache_key} embeddings for {len(sequences)} sequences ...")
    result = []
    for seq in sequences:
        embs = embed_texts(seq['texts'])
        result.append(embs)

    # Save to cache
    flat = np.concatenate(result, axis=0)
    np.save(cache_path, flat)
    with open(meta_path, 'w') as f:
        f.write(content_hash)
    print(f"[embedder] Saved {cache_key} embeddings to cache.")
    return result


def embed_single_text(text: str) -> np.ndarray:
    """Embed a single string. Returns shape (384,)."""
    return embed_texts([text])[0]


if __name__ == '__main__':
    from data_loader import load_sequences
    train, val = load_sequences()
    train_embs = embed_sequences(train, cache_key='train')
    print(f"Train embeddings: {len(train_embs)} sequences, shape of first: {train_embs[0].shape}")
