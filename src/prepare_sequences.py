"""Fit vocabulary and length on training only; encode fixed partitions."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from tokenization import tokenize, build_vocabulary, encode, TOKEN_PATTERN

ROOT = Path(__file__).resolve().parents[1]


def main():
    config = json.loads((ROOT / "configs/sequences.json").read_text())
    input_dir = ROOT / "data/processed/ag_news"
    output_dir = input_dir / "sequences"
    artifact_dir = ROOT / "models/lstm"
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(input_dir / "train.parquet")
    train_tokens = [tokenize(text) for text in train.raw_text]
    vocabulary = build_vocabulary(train_tokens, config["max_vocabulary_size"], config["min_frequency"])
    lengths = np.array([len(tokens) for tokens in train_tokens])
    percentile_length = int(np.percentile(lengths, config["length_percentile"], method="higher"))
    max_length = math.ceil(percentile_length / config["length_multiple"]) * config["length_multiple"]
    vocab_json = json.dumps(vocabulary, ensure_ascii=False, sort_keys=True, indent=2)+"\n"
    vocabulary_hash = hashlib.sha256(vocab_json.encode("utf-8")).hexdigest()
    (artifact_dir / "vocabulary.json").write_text(vocab_json, encoding="utf-8")
    metadata = {"config": config, "token_pattern": TOKEN_PATTERN, "lowercase": True, "input": "raw text; tokenize applies clean_text once", "pad_id": 0, "unk_id": 1, "vocabulary_size": len(vocabulary), "vocabulary_sha256": vocabulary_hash, "max_length": max_length, "padding": "right", "truncation": "right", "label_names": ["World", "Sports", "Business", "Sci/Tech"], "fit_split": "train", "training_length_percentile_value": percentile_length}
    (artifact_dir / "tokenizer_config.json").write_text(json.dumps(metadata, indent=2)+"\n")
    report = {**metadata, "splits": {}}
    for split in ("train", "validation", "test"):
        frame = train if split == "train" else pd.read_parquet(input_dir / f"{split}.parquet")
        tokens = train_tokens if split == "train" else [tokenize(text) for text in frame.raw_text]
        pairs = [encode(document, vocabulary, max_length) for document in tokens]
        ids = np.stack([pair[0] for pair in pairs])
        effective_lengths = np.array([pair[1] for pair in pairs], dtype=np.int64)
        labels = frame.label.to_numpy(dtype=np.int64)
        source_ids = frame.source_id.to_numpy(dtype=str)
        destination = output_dir / f"{split}.npz"
        np.savez_compressed(destination, input_ids=ids, lengths=effective_lengths, labels=labels, source_ids=source_ids, vocabulary_sha256=np.array(vocabulary_hash))
        with np.load(destination, allow_pickle=False) as saved:
            for key, original in (("input_ids", ids), ("lengths", effective_lengths), ("labels", labels), ("source_ids", source_ids)):
                if not np.array_equal(saved[key], original):
                    raise RuntimeError(f"Round-trip mismatch: {split}/{key}")
        if ids.min() < 0 or ids.max() >= len(vocabulary) or (effective_lengths < 1).any():
            raise RuntimeError("Invalid encoded sequence")
        report["splits"][split] = {"rows": len(frame), "shape": list(ids.shape), "truncated_documents": sum(len(document) > max_length for document in tokens), "unknown_tokens_after_truncation": int((ids == 1).sum()), "unknown_token_rate_after_truncation": float((ids == 1).sum()/effective_lengths.sum()), "source_parquet_sha256": hashlib.sha256((input_dir / f"{split}.parquet").read_bytes()).hexdigest()}
    report["note"] = "Test encoded using fixed training-derived settings; no model evaluation or test-driven tuning. Saved arrays verified by reload. Near-duplicate detection not performed."
    (ROOT / "reports/sequence_summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
