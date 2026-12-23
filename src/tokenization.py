"""Deterministic word/punctuation tokenizer shared by preparation and inference."""
import re
from collections import Counter

import numpy as np

from preprocessing import clean_text

PAD_ID = 0
UNK_ID = 1
TOKEN_PATTERN = r"\w+(?:['’]\w+)*|[^\w\s]"


def tokenize(raw_text):
    """Accept raw text; apply shared cleaning once, then lowercase and tokenize."""
    return re.findall(TOKEN_PATTERN, clean_text(raw_text).lower())


def build_vocabulary(documents, max_size=30000, min_frequency=2):
    if max_size < 2 or min_frequency < 1:
        raise ValueError("Invalid vocabulary limits")
    counts = Counter(token for document in documents for token in document)
    selected = sorted((word for word, count in counts.items() if count >= min_frequency), key=lambda word: (-counts[word], word))[:max_size-2]
    vocabulary = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
    vocabulary.update({word: i+2 for i, word in enumerate(selected)})
    return vocabulary


def encode(tokens, vocabulary, max_length):
    if max_length < 1 or not tokens:
        raise ValueError("Positive max_length and nonempty tokens required")
    ids = np.zeros(max_length, dtype=np.int32)
    length = min(len(tokens), max_length)
    ids[:length] = [vocabulary.get(token, UNK_ID) for token in tokens[:length]]
    return ids, length
