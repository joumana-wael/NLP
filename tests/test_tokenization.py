import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tokenization import tokenize, build_vocabulary, encode


def test_tokenization():
    assert tokenize("  AT&amp;T isn't down 10%! ") == ["at", "&", "t", "isn't", "down", "10", "%", "!"]


def test_vocabulary_limits_and_deterministic_ties():
    docs = [["b", "a", "a", "b", "rare"]]
    assert build_vocabulary(docs, 3, 2) == {"<PAD>": 0, "<UNK>": 1, "a": 2}
    assert build_vocabulary(docs, 4, 2) == build_vocabulary([list(reversed(docs[0]))], 4, 2)


def test_unknown_padding_truncation_and_no_vocab_mutation():
    vocab = build_vocabulary([["known", "known"]])
    original = dict(vocab)
    ids, length = encode(["known", "validation_only"], vocab, 4)
    np.testing.assert_array_equal(ids, [2, 1, 0, 0])
    assert length == 2 and vocab == original
    ids, length = encode(["known", "unseen", "known"], vocab, 2)
    np.testing.assert_array_equal(ids, [2, 1])
    assert length == 2


def test_empty_rejected():
    with pytest.raises(ValueError):
        tokenize("  ")
    with pytest.raises(ValueError):
        encode([], {"<PAD>": 0, "<UNK>": 1}, 4)
