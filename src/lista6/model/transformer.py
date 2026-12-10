"""Character-level Transformer for predicting the next token in a name."""

import torch
from torch import nn

from ..data.tokenizer import VOCAB
from .attention import CausalSelfAttention
from .embeddings import NameEmbeddings


class NameTransformer(nn.Module):
    """Predict next-token logits at every position of the input."""

    def __init__(self, d_model: int, max_sequence_length: int, num_layers: int = 2,
                 *, output_hidden_dim: int | None = None) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError('num_layers must be positive')
        if output_hidden_dim is not None and (type(output_hidden_dim) is not int or output_hidden_dim < 1):
            raise ValueError('output_hidden_dim must be a positive integer or None')

        self.embeddings = NameEmbeddings(d_model, max_sequence_length)
        self.attention_layers = nn.ModuleList(
            CausalSelfAttention(d_model) for _ in range(num_layers)
        )
        if output_hidden_dim is None:
            self.output = nn.Linear(d_model, len(VOCAB))
        else:
            self.output = nn.Sequential(
                nn.Linear(d_model, output_hidden_dim),
                nn.GELU(),
                nn.Linear(output_hidden_dim, len(VOCAB)),
            )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Transform [batch, length] into logits shaped [batch, length, vocabulary]."""
        x = self.embeddings(input_ids)
        for attention in self.attention_layers:
            x = x + attention(x)
        return self.output(x)
