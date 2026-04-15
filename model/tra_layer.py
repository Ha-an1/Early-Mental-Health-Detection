"""
tra_layer.py
Temporal Risk Accumulation (TRA) – a custom PyTorch module that maintains
a running risk signal across timesteps using learned α and β parameters.

risk_t = sigmoid(α) * risk_{t-1} + sigmoid(β) * tanh(W_r · h_t + b_r)

This explicitly models how psychological burden accumulates or dissipates
gradually over time, rather than relying solely on the LSTM hidden state.
"""
import torch
import torch.nn as nn


class TRALayer(nn.Module):
    """
    Temporal Risk Accumulation Layer.

    Args:
        hidden_size (int): Dimension of the LSTM hidden state.
        risk_dim    (int): Dimension of the risk embedding (default 32).
    """

    def __init__(self, hidden_size: int, risk_dim: int = 32):
        super().__init__()
        self.risk_dim = risk_dim

        # Projection from LSTM hidden → risk update
        self.W_r = nn.Linear(hidden_size, risk_dim)

        # Learnable scalars: α (retention) and β (update strength)
        # Initialise alpha around 0.9 (sigmoid(2.2) approx 0.9)
        # Initialise beta around 0.3 (sigmoid(-0.8) approx 0.31)
        self.alpha_raw = nn.Parameter(torch.tensor([2.2]))
        self.beta_raw  = nn.Parameter(torch.tensor([-0.8]))

        # Scalar risk → single score projection
        self.score_proj = nn.Linear(risk_dim, 1)
        nn.init.xavier_normal_(self.score_proj.weight, gain=2.0)
        nn.init.constant_(self.score_proj.bias, 0.0)

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_raw)

    @property
    def beta(self) -> torch.Tensor:
        return torch.sigmoid(self.beta_raw)

    def forward(self, hidden_states: torch.Tensor):
        """
        Args:
            hidden_states: (batch, seq_len, hidden_size)

        Returns:
            risk_vectors:    (batch, seq_len, risk_dim)  – risk embedding each step
            risk_trajectory: (batch, seq_len)            – scalar risk score each step
        """
        batch, seq_len, _ = hidden_states.shape
        device = hidden_states.device

        # Initial risk vector (zeros)
        risk = torch.zeros(batch, self.risk_dim, device=device)

        risk_vectors    = []
        risk_trajectory = []

        for t in range(seq_len):
            h_t = hidden_states[:, t, :]                      # (batch, hidden)
            update = torch.tanh(self.W_r(h_t))                # (batch, risk_dim)
            risk   = self.alpha * risk + self.beta * update   # accumulate
            risk_vectors.append(risk)

            # Project to scalar and sigmoid → [0,1] risk score
            score = torch.sigmoid(self.score_proj(risk))       # (batch, 1)
            risk_trajectory.append(score.squeeze(-1))

        risk_vectors    = torch.stack(risk_vectors, dim=1)    # (batch, seq_len, risk_dim)
        risk_trajectory = torch.stack(risk_trajectory, dim=1) # (batch, seq_len)

        return risk_vectors, risk_trajectory
