# 🧠 AI-Based Early Mental Health Risk Detection from Text

A sequential deep learning system that models mental health deterioration as a **temporal process** using LSTM and a custom Temporal Risk Accumulation (TRA) layer.

---

## Project Structure

```
TARP/
├── cleaned_dataset_v2.csv       # Synthetic temporal dataset (24 users × 25 days)
├── requirements.txt
├── model/
│   ├── data_loader.py           # CSV → per-user sequences
│   ├── embedder.py              # MiniLM sentence embedding + cache
│   ├── tra_layer.py             # Temporal Risk Accumulation (TRA) layer
│   ├── lstm_model.py            # LSTM + TRA + classifier model
│   ├── train.py                 # Training script
│   ├── evaluate.py              # Evaluation + trajectory plots
│   ├── cache/                   # Cached sentence embeddings
│   ├── saved/                   # Saved model checkpoints
│   └── plots/                   # Evaluation plots
└── app/
    └── app.py                   # Streamlit application
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python -m model.train
```
This will:
- Load and embed all diary entries (MiniLM, cached to `model/cache/`)
- Train the LSTM+TRA model for 60 epochs
- Save the best checkpoint to `model/saved/best_model.pt`

### 3. Evaluate
```bash
python -m model.evaluate
```
Outputs classification report, confusion matrix, and saves plots to `model/plots/`.

### 4. Run the App
```bash
streamlit run app/app.py
```

---

## Model Architecture

```
Diary Text → MiniLM Embedding (384-dim)
           → LSTM (2-layer, 128 hidden, dropout=0.3)
           → TRA Layer (α·risk_{t-1} + β·tanh(W·h_t))
           → Classifier (128+32 → 64 → 4 classes)
```

**Loss** = CrossEntropy (class-weighted) + λ·TemporalSmoothnessRegularization

## Mental Health States
| State | Label         | Score Range |
|-------|---------------|-------------|
| 0     | Low Risk      | 0–25        |
| 1     | Mild Risk     | 25–50       |
| 2     | Moderate Risk | 50–75       |
| 3     | High Risk     | 75–100      |

## Dataset
Synthetic longitudinal dataset simulating realistic diary entries across 24 users:
- **Decline trajectories** (gradual onset → peak)
- **Recovery trajectories** (peak → gradual improvement)
- **Fluctuating trajectories** (mixed patterns)

Triggers include: job loss, academic stress, relationship issues, health challenges, social isolation.
