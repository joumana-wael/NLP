"""Clean AG News and save deterministic, stratified partitions."""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]


def load_split(name):
    files = sorted((ROOT / "data/raw/ag_news").glob(f"{name}-*.parquet"))
    if not files:
        raise FileNotFoundError("Run src/download_data.py first")
    frame = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    frame["source_id"] = [f"{name}:{i}" for i in range(len(frame))]
    frame = frame.rename(columns={"text": "raw_text"})
    frame["text"] = frame.raw_text.map(clean_text)
    return frame


def partition(training, test, seed=42, validation_fraction=0.1):
    # Stop for review rather than silently removing or relabeling records.
    combined = pd.concat([training, test])
    if combined.text.duplicated().any():
        raise ValueError("Duplicate cleaned texts found; review duplicate policy before splitting")
    train, validation = train_test_split(training, test_size=validation_fraction,
                                         stratify=training.label, random_state=seed)
    return {"train": train.sort_index(), "validation": validation.sort_index(), "test": test}


def deduplicate(training, test):
    counts = {}
    overlap = training.text.isin(set(test.text))
    counts["training_rows_overlapping_test"] = int(overlap.sum())
    training = training.loc[~overlap].copy()
    conflicting = training.groupby("text").label.nunique()
    ambiguous = training.text.isin(conflicting[conflicting > 1].index)
    counts["training_rows_with_conflicting_labels"] = int(ambiguous.sum())
    training = training.loc[~ambiguous].copy()
    counts["redundant_training_rows"] = int(training.text.duplicated().sum())
    return training.drop_duplicates("text", keep="first"), counts


def main():
    config = json.loads((ROOT / "configs/preprocessing.json").read_text())
    training, test = load_split("train"), load_split("test")
    if training.label.isna().any() or test.label.isna().any() or not pd.concat([training.label, test.label]).isin(range(4)).all():
        raise ValueError("Invalid labels")
    training, removals = deduplicate(training, test)
    partitions = partition(training, test, **config)
    output = ROOT / "data/processed/ag_news"
    output.mkdir(parents=True, exist_ok=True)
    summary = {"config": config, "cleaning": "HTML entity decoding, NFC Unicode normalization, whitespace normalization; preserve case, punctuation, numbers, and stop words", "splits": {}}
    for name, frame in partitions.items():
        frame.to_parquet(output / f"{name}.parquet", index=False)
        summary["splits"][name] = {"rows": len(frame), "class_counts": {str(k): int(v) for k,v in frame.label.value_counts().sort_index().items()}, "changed_text_rows": int((frame.raw_text != frame.text).sum())}
    pd.concat([frame[["source_id"]].assign(split=name) for name,frame in partitions.items()]).to_csv(output / "split_assignments.csv", index=False)
    summary["removed_training_rows"] = removals
    summary["cleaned_text_overlap"] = 0
    summary["note"] = "No learned preprocessing fitted. Official test rows and labels preserved. Near-duplicate detection is not included."
    (ROOT / "reports/preprocessing_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
