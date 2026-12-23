import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lstm_model import TopicLSTM
from train_lstm import load_sequences, run_epoch, vocabulary_checksum


def test_padding_and_unsorted_batch():
    torch.manual_seed(42)
    model = TopicLSTM(20, 8, 8, 0).eval()
    ids = torch.tensor([[2,3,0,0], [4,5,6,7]])
    lengths = torch.tensor([2,4])
    with torch.no_grad():
        logits = model(ids, lengths)
        single = model(ids[:1,:2], lengths[:1])
        extended = model(torch.nn.functional.pad(ids,(0,3)), lengths)
    assert logits.shape == (2,4)
    torch.testing.assert_close(logits[:1], single)
    torch.testing.assert_close(logits, extended)


def test_training_changes_weights_and_evaluation_does_not():
    torch.manual_seed(42)
    model = TopicLSTM(20,8,8,0)
    data = TensorDataset(torch.tensor([[2,3],[4,5],[6,7],[8,9]]), torch.tensor([2,2,2,2]), torch.tensor([0,1,2,3]))
    loader = DataLoader(data, batch_size=2)
    before = model.classifier.weight.detach().clone()
    metrics, _, _ = run_epoch(model, loader, torch.device("cpu"), torch.optim.Adam(model.parameters()))
    assert metrics["loss"] > 0
    assert not torch.equal(before, model.classifier.weight)
    assert torch.count_nonzero(model.embedding.weight[0]) == 0
    before = {key: value.clone() for key,value in model.state_dict().items()}
    run_epoch(model, loader, torch.device("cpu"))
    for key,value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])


def test_reject_mismatched_vocabulary(tmp_path):
    path = tmp_path / "data.npz"
    np.savez(path, vocabulary_sha256=np.array("wrong"))
    with pytest.raises(ValueError, match="vocabulary"):
        load_sequences(path, {"vocabulary_sha256": "expected"})


def test_vocabulary_checksum_portable_newlines(tmp_path):
    windows = tmp_path / "windows.json"
    linux = tmp_path / "linux.json"
    windows.write_bytes(b'{\r\n  "word": 2\r\n}\r\n')
    linux.write_bytes(b'{\n  "word": 2\n}\n')
    assert vocabulary_checksum(windows) == vocabulary_checksum(linux)
