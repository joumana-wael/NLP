"""Train on training sequences and select checkpoints on validation macro F1."""
import argparse
import hashlib
import importlib.metadata
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lstm_model import TopicLSTM

ROOT = Path(__file__).resolve().parents[1]


def vocabulary_checksum(path):
    # Preparation hashes UTF-8 JSON before Windows translates LF to CRLF.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def load_sequences(path, metadata, limit=None):
    with np.load(path, allow_pickle=False) as data:
        if str(data["vocabulary_sha256"].item()) != metadata["vocabulary_sha256"]:
            raise ValueError("Sequence vocabulary does not match tokenizer")
        ids, lengths, labels = (data[key].copy() for key in ("input_ids", "lengths", "labels"))
        sources = data["source_ids"].copy()
    if ids.ndim != 2 or ids.shape[1] != metadata["max_length"] or len(ids) == 0:
        raise ValueError("Invalid input dimensions")
    if lengths.shape != (len(ids),) or labels.shape != (len(ids),) or sources.shape != (len(ids),):
        raise ValueError("Misaligned sequence fields")
    if ids.min() < 0 or ids.max() >= metadata["vocabulary_size"] or lengths.min() < 1 or lengths.max() > ids.shape[1] or labels.min() < 0 or labels.max() >= 4:
        raise ValueError("Invalid token, length or label")
    mask = np.arange(ids.shape[1])[None, :] < lengths[:, None]
    if (ids[mask] == 0).any() or (ids[~mask] != 0).any():
        raise ValueError("Padding does not match sequence lengths")
    if limit:
        selection = np.random.default_rng(42).permutation(len(ids))[:limit]
        ids, lengths, labels, sources = (array[selection] for array in (ids, lengths, labels, sources))
    return TensorDataset(torch.as_tensor(ids, dtype=torch.long), torch.as_tensor(lengths, dtype=torch.long), torch.as_tensor(labels, dtype=torch.long)), sources


def run_epoch(model, loader, device, optimizer=None, gradient_clip=1.0):
    model.train(optimizer is not None)
    total_loss, count, targets, predictions = 0.0, 0, [], []
    criterion = nn.CrossEntropyLoss()
    with torch.set_grad_enabled(optimizer is not None):
        for ids, lengths, labels in loader:
            ids, labels = ids.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(ids, lengths)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            if optimizer is not None:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
            total_loss += loss.item() * len(labels)
            count += len(labels)
            targets.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
    return {"loss": total_loss/count, "accuracy": accuracy_score(targets, predictions), "macro_f1": f1_score(targets, predictions, labels=range(4), average="macro", zero_division=0)}, targets, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Two epochs on small subsets; not a performance experiment")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", type=Path, help="New run directory, optionally on mounted Google Drive")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/lstm.json").read_text())
    if args.smoke:
        config.update(epochs=2, embedding_dim=16, hidden_dim=16, batch_size=32)
    if config["epochs"] < 1 or config["patience"] < 1:
        raise ValueError("epochs and patience must be positive")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    metadata = json.loads((ROOT / "models/lstm/tokenizer_config.json").read_text())
    vocabulary_path = ROOT / "models/lstm/vocabulary.json"
    if vocabulary_checksum(vocabulary_path) != metadata["vocabulary_sha256"]:
        raise ValueError("Vocabulary checksum mismatch")
    sequence_dir = ROOT / "data/processed/ag_news/sequences"
    training, train_sources = load_sequences(sequence_dir / "train.npz", metadata, 256 if args.smoke else None)
    validation, valid_sources = load_sequences(sequence_dir / "validation.npz", metadata, 128 if args.smoke else None)
    if set(train_sources) & set(valid_sources):
        raise ValueError("Training/validation source overlap")
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(training, batch_size=config["batch_size"], shuffle=True, generator=generator)
    valid_loader = DataLoader(validation, batch_size=config["batch_size"], shuffle=False)
    output = args.output_dir or ROOT / "models/lstm" / ("smoke" if args.smoke else "training")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Choose a new empty output directory: {output}")
    for name in ("vocabulary.json", "tokenizer_config.json"):
        shutil.copy2(ROOT / "models/lstm" / name, output / name)
    architecture = {"vocabulary_size": metadata["vocabulary_size"], "embedding_dim": config["embedding_dim"], "hidden_dim": config["hidden_dim"], "dropout": config["dropout"]}
    model = TopicLSTM(**architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    history, best_score, stale = [], -1.0, 0
    started = time.perf_counter()
    for epoch in range(1, config["epochs"]+1):
        train_metrics, _, _ = run_epoch(model, train_loader, device, optimizer, config["gradient_clip"])
        valid_metrics, _, valid_predictions = run_epoch(model, valid_loader, device)
        row = {"epoch": epoch, "train": train_metrics, "validation": valid_metrics}
        history.append(row)
        print(json.dumps(row), flush=True)
        if valid_metrics["macro_f1"] > best_score:
            best_score, stale = valid_metrics["macro_f1"], 0
            checkpoint = {"state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()}, "architecture": architecture, "epoch": epoch, "validation_macro_f1": best_score, "vocabulary_sha256": metadata["vocabulary_sha256"], "smoke": args.smoke}
            temporary = output / "best.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(output / "best.pt")
            best_predictions = valid_predictions
        else:
            stale += 1
        (output / "history.json").write_text(json.dumps(history, indent=2)+"\n")
        if stale >= config["patience"]:
            break
    saved = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    restored = TopicLSTM(**saved["architecture"]).to(device)
    restored.load_state_dict(saved["state_dict"])
    metrics, targets, predictions = run_epoch(restored, valid_loader, device)
    if predictions != best_predictions:
        raise RuntimeError("Saved checkpoint predictions differ from selected model")
    report = {"smoke": args.smoke, "performance_claim": not args.smoke, "config": config, "device": str(device), "training_rows": len(training), "validation_rows": len(validation), "best_epoch": saved["epoch"], "metrics": metrics, "classification_report": classification_report(targets, predictions, labels=range(4), target_names=metadata["label_names"], output_dict=True, zero_division=0), "confusion_matrix": confusion_matrix(targets, predictions, labels=range(4)).tolist(), "label_order": metadata["label_names"], "history": history, "seconds": time.perf_counter()-started, "test_evaluated": False, "checkpoint_reload_verified": True, "versions": {name: importlib.metadata.version(name) for name in ["torch", "numpy", "scikit-learn"]}}
    (output / "results.json").write_text(json.dumps(report, indent=2)+"\n")
    print(f"Finished. Artifacts: {output}. Smoke run: {args.smoke}", flush=True)


if __name__ == "__main__":
    main()
