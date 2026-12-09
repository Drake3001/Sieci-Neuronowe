"""Learned character and position embeddings for name sequences."""

import torch
from torch import nn

from ..data.tokenizer import PAD, VOCAB


class NameEmbeddings(nn.Module):
    """Map batched token IDs to the sum of character and position vectors."""

    def __init__(self, d_model: int, max_sequence_length: int) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError('d_model must be positive')
        if max_sequence_length < 1:
            raise ValueError('max_sequence_length must be positive')

        self.char_embedding = nn.Embedding(len(VOCAB), d_model, padding_idx=PAD)
        self.position_embedding = nn.Embedding(max_sequence_length, d_model)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Transform [batch, length] token IDs into [batch, length, d_model]."""
        if input_ids.ndim != 2:
            raise ValueError('input_ids must have shape [batch, length]')
        length = input_ids.size(1)
        if length > self.position_embedding.num_embeddings:
            raise ValueError('Input sequence exceeds max_sequence_length')

        positions = torch.arange(length, device=input_ids.device)
        return self.char_embedding(input_ids) + self.position_embedding(positions)
