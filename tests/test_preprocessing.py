import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preprocessing import clean_text
from prepare_data import partition, deduplicate


def test_cleaning_preserves_meaning():
    assert clean_text("  AT&amp;T\n isn't down 10%!  ") == "AT&T isn't down 10%!"
    assert clean_text("Cafe\u0301") == "Café"


@pytest.mark.parametrize("text", ["", " \n\t"])
def test_empty_input(text):
    with pytest.raises(ValueError):
        clean_text(text)


def test_nonstring_input():
    with pytest.raises(TypeError):
        clean_text(None)


def test_split_reproducibility_and_integrity():
    training = pd.DataFrame({"text": [f"text {i}" for i in range(80)], "label": [i % 4 for i in range(80)]})
    test = pd.DataFrame({"text": ["held out"], "label": [0]})
    first, second = partition(training, test), partition(training, test)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])
    assert len(first["train"]) == 72
    assert first["validation"].label.value_counts().to_dict() == {0: 2, 1: 2, 2: 2, 3: 2}
    assert set(first["train"].index).isdisjoint(first["validation"].index)
    assert set(first["train"].index) | set(first["validation"].index) == set(training.index)
    pd.testing.assert_frame_equal(first["test"], test)
    with pytest.raises(ValueError):
        partition(training, training.iloc[:1])


def test_duplicate_policy():
    training = pd.DataFrame({"text": ["same", "same", "conflict", "conflict", "test overlap", "unique"], "label": [0, 0, 0, 1, 2, 3]})
    test = pd.DataFrame({"text": ["test overlap"], "label": [2]})
    cleaned, counts = deduplicate(training, test)
    assert cleaned.text.tolist() == ["same", "unique"]
    assert counts == {"training_rows_overlapping_test": 1, "training_rows_with_conflicting_labels": 2, "redundant_training_rows": 1}
