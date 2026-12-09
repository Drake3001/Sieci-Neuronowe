"""Fixed character vocabulary and normalization, independent of the dataset."""

import re
import string
import unicodedata

PAD, BOS, EOS = 0, 1, 2
VOCAB = {'PAD': PAD, 'BOS': BOS, 'EOS': EOS,
         **{char: index for index, char in enumerate(string.ascii_lowercase, 3)}}
NORMALIZATION_VERSION = 1
_REPLACEMENTS = str.maketrans({'ł': 'l', 'ø': 'o', 'ß': 'ss', 'æ': 'ae', 'œ': 'oe'})


def normalize_name(value: str) -> str:
    """Normalize accents; preserve other characters so callers can reject them."""
    value = value.strip().lower().translate(_REPLACEMENTS)
    return ''.join(char for char in unicodedata.normalize('NFKD', value)
                   if not unicodedata.combining(char))


def valid_name(value: str, max_name_length: int) -> bool:
    return bool(re.fullmatch('[a-z]+', value)) and len(value) <= max_name_length


def encode_name(name: str, max_name_length: int = 16) -> tuple[list[int], list[int]]:
    """Return shifted sequences padded to max_name_length + 1."""
    if max_name_length < 1 or not valid_name(name, max_name_length):
        raise ValueError('Expected a normalized name of 1..max_name_length ASCII letters')
    letters = [VOCAB[char] for char in name]
    padding = [PAD] * (max_name_length - len(name))
    return [BOS, *letters, *padding], [*letters, EOS, *padding]
