"""Verify imported weights against local validation sequences, never test data."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
from lstm_model import TopicLSTM
from train_lstm import ROOT, load_sequences, run_epoch, vocabulary_checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    path = args.run_dir
    metadata = json.loads((path / "tokenizer_config.json").read_text())
    original = json.loads((path / "results.json").read_text())
    if vocabulary_checksum(path / "vocabulary.json") != metadata["vocabulary_sha256"]:
        raise ValueError("Vocabulary checksum mismatch")
    checkpoint = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["vocabulary_sha256"] != metadata["vocabulary_sha256"] or checkpoint["epoch"] != original["best_epoch"] or checkpoint["smoke"]:
        raise ValueError("Checkpoint metadata mismatch or smoke checkpoint")
    data, _ = load_sequences(ROOT / "data/processed/ag_news/sequences/validation.npz", metadata)
    torch.set_num_threads(2)
    model = TopicLSTM(**checkpoint["architecture"])
    model.load_state_dict(checkpoint["state_dict"])
    metrics, targets, predictions = run_epoch(model, DataLoader(data, batch_size=128), torch.device("cpu"))
    matrix = confusion_matrix(targets, predictions, labels=range(4)).tolist()
    matched = matrix == original["confusion_matrix"]
    report = {"run_directory": str(path), "validation_rows": len(data), "best_epoch": checkpoint["epoch"], "local_metrics": metrics, "colab_metrics": original["metrics"], "confusion_matrix_matches_colab": matched, "vocabulary_verified": True, "test_evaluated": False}
    (ROOT / "reports/lstm_import_verification.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    if not matched:
        raise RuntimeError("Validation matrix differs; investigate before comparing models")


if __name__ == "__main__":
    main()
