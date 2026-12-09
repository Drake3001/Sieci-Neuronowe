"""Single-head causal self-attention for character sequences."""

import math

import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    """Mix each position with itself and earlier positions in the sequence."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError('d_model must be positive')

        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.scale = math.sqrt(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform [batch, length, d_model] into a tensor of the same shape."""
        queries = self.query(x)
        keys = self.key(x)
        values = self.value(x)
        scores = (queries @ keys.transpose(-2, -1)) / self.scale

        length = x.size(1)
        future_positions = torch.ones(
            (length, length), dtype=torch.bool, device=x.device,
        ).triu(diagonal=1)
        weights = torch.softmax(scores.masked_fill(future_positions, -torch.inf), dim=-1)
        return weights @ values
