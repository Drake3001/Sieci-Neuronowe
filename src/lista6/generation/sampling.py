"""Sample names from next-character predictions."""

from pathlib import Path
from sys import float_info

import torch

from lista5.training import resolve_device

from ..data.tokenizer import BOS, EOS, PAD, VOCAB
from ..model.checkpoints import load_checkpoint


LETTERS = {index: token for token, index in VOCAB.items() if index not in (PAD, BOS, EOS)}


def _next_token_probabilities(logits, temperature, top_k, *, allow_end):
    allowed = logits.to(dtype=torch.float64, copy=True)
    allowed[..., [PAD, BOS]] = -torch.inf
    if not allow_end:
        allowed[..., EOS] = -torch.inf
    if top_k is not None:
        values, indices = allowed.topk(top_k)
        allowed = torch.full_like(allowed, -torch.inf).scatter_(-1, indices, values)

    # Center before scaling so small temperatures cannot overflow the largest logit.
    centered = allowed - allowed.amax(dim=-1, keepdim=True)
    divisor = centered.new_tensor(temperature)
    return (centered / divisor).softmax(dim=-1)


@torch.inference_mode()
def generate_names(checkpoint: str | Path, *, temperature: float = 1.0,
                   top_k: int | None = None, count: int = 10, seed: int = 42,
                   device: str = 'auto') -> list[str]:
    """Sample normalized names from a checkpoint, starting each at BOS."""
    if type(temperature) not in (float, int) or not 0 < temperature <= float_info.max:
        raise ValueError('temperature must be finite and greater than zero')
    if top_k is not None and (type(top_k) is not int or not 1 <= top_k <= len(LETTERS) + 1):
        raise ValueError(f'top_k must be an integer between 1 and {len(LETTERS) + 1}')
    if type(count) is not int or count < 1:
        raise ValueError('count must be a positive integer')
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError('seed must be an integer in the PyTorch seed range')

    device = resolve_device(device)
    model, _ = load_checkpoint(checkpoint, device)
    max_length = model.embeddings.position_embedding.num_embeddings - 1
    if max_length < 1:
        raise ValueError(f'{checkpoint}: generation requires at least two model positions')

    generator = torch.Generator(device=device).manual_seed(seed)
    names = []
    for _ in range(count):
        tokens = [BOS]
        for position in range(max_length):
            input_ids = torch.tensor([tokens], device=device)
            probabilities = _next_token_probabilities(
                model(input_ids)[0, -1], temperature, top_k, allow_end=position > 0,
            )
            token = torch.multinomial(probabilities, 1, generator=generator).item()
            if token == EOS:
                break
            tokens.append(token)
        names.append(''.join(LETTERS[token] for token in tokens[1:]))
    return names


@torch.inference_mode()
def sample_name_batches(model, *, count, temperature, top_k, seed, device, batch_size=128):
    """Sample multiple independent name sequences per model forward pass."""
    max_length = model.embeddings.position_embedding.num_embeddings - 1
    generator = torch.Generator(device=device).manual_seed(seed)
    names = []
    for start in range(0, count, batch_size):
        size = min(batch_size, count - start)
        tokens = torch.full((size, 1), BOS, device=device)
        finished = torch.zeros(size, dtype=torch.bool, device=device)
        for position in range(max_length):
            probabilities = _next_token_probabilities(
                model(tokens)[..., -1, :], temperature, top_k, allow_end=position > 0,
            )
            next_tokens = torch.multinomial(probabilities, 1, generator=generator)
            tokens = torch.cat((tokens, next_tokens), dim=-1)
            finished |= next_tokens.squeeze(-1).eq(EOS)
            if finished.all():
                break
        for row in tokens[:, 1:].tolist():
            end = row.index(EOS) if EOS in row else len(row)
            names.append(''.join(LETTERS[token] for token in row[:end]))
    return names
