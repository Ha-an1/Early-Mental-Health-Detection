"""
lstm_model.py
LSTM + Temporal Risk Accumulation (TRA) model for mental health state classification.

Architecture:
    Embedding (384) → LSTM (2-layer, 128 hidden) → TRA Layer → Classifier (4 classes)

The final hidden state of the LSTM is concatenated with the final TRA risk
vector and fed through a two-layer MLP to predict the mental health state.

The model also returns the full risk_trajectory (seq_len,) for visualisation.
"""
import torch
import torch.nn as nn
from .tra_layer import TRALayer


class MentalHealthModel(nn.Module):
    """
    Temporal Mental Health Risk Assessment Model.

    Args:
        embed_dim   (int): Input embedding dimension (384 for MiniLM).
        hidden_size (int): LSTM hidden state size.
        num_layers  (int): Number of LSTM layers.
        risk_dim    (int): TRA risk vector dimension.
        num_classes (int): Number of output mental health states.
        dropout     (float): Dropout probability.
    """

    def __init__(
        self,
        embed_dim: int   = 384,
        hidden_size: int = 128,
        num_layers: int  = 2,
        risk_dim: int    = 32,
        num_classes: int = 4,
        dropout: float   = 0.3,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.tra = TRALayer(hidden_size=hidden_size, risk_dim=risk_dim)

        # Classifier: concatenate last LSTM hidden + last TRA risk vector
        classifier_in = hidden_size + risk_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_in),
            nn.Linear(classifier_in, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, embeddings: torch.Tensor):
        """
        Args:
            embeddings: (batch, seq_len, embed_dim) – pre-computed sentence embeddings

        Returns:
            logits:          (batch, num_classes) – classification logits for final state
            risk_trajectory: (batch, seq_len)     – per-step scalar risk scores [0,1]
        """
        lstm_out, _ = self.lstm(embeddings)            # (batch, seq_len, hidden)

        risk_vectors, risk_trajectory = self.tra(lstm_out)

        # Use the final timestep for classification
        last_hidden = lstm_out[:, -1, :]              # (batch, hidden)
        last_risk   = risk_vectors[:, -1, :]          # (batch, risk_dim)

        combined = torch.cat([last_hidden, last_risk], dim=-1)  # (batch, hidden+risk_dim)
        logits   = self.classifier(combined)                    # (batch, num_classes)

        return logits, risk_trajectory
