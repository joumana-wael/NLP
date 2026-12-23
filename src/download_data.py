"""Download an immutable AG News snapshot and report basic data quality."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DATASET = "fancyzhx/ag_news"
REVISION = "eb185aade064a813bc0b7f42de02595523103ca4"
LABELS = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}


def fetch_json(url):
    with urlopen(Request(url, headers={"User-Agent": "ag-news-course-project"}), timeout=120) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true", help="Download without requiring pandas or running the data audit")
    args = parser.parse_args()
    if not args.download_only:
        import pandas as pd
    destination = ROOT / "data/raw/ag_news"
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        revision = json.loads(manifest_path.read_text(encoding="utf-8"))["revision"]
    else:
        revision = REVISION
    files = fetch_json(f"https://huggingface.co/api/datasets/{DATASET}/tree/{revision}/data")
    manifest = {"dataset": DATASET, "revision": revision, "checked_at": datetime.now(timezone.utc).isoformat(), "files": []}
    frames = {}
    summary = {"dataset": DATASET, "revision": revision, "labels": LABELS, "splits": {}}
    for split, expected in (("train", 120000), ("test", 7600)):
        shards = [item for item in files if item["path"].startswith(f"data/{split}-") and item["path"].endswith(".parquet")]
        if not shards:
            raise ValueError(f"No parquet files found for {split}")
        parts = []
        for item in shards:
            target = destination / Path(item["path"]).name
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{item['path']}"
            expected_hash = item.get("lfs", {}).get("oid")
            if not target.exists():
                print(f"Downloading {target.name}", flush=True)
                temporary = target.with_suffix(".part")
                with urlopen(url, timeout=120) as response, temporary.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                if temporary.stat().st_size != item["size"]:
                    raise ValueError(f"Size mismatch: {target.name}")
                if expected_hash and hashlib.sha256(temporary.read_bytes()).hexdigest() != expected_hash:
                    raise ValueError(f"Checksum mismatch: {target.name}")
                temporary.replace(target)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if target.stat().st_size != item["size"] or (expected_hash and digest != expected_hash):
                raise ValueError(f"Invalid existing file: {target}. Remove it and retry.")
            manifest["files"].append({"path": target.name, "url": url, "bytes": target.stat().st_size, "sha256": digest})
            if not args.download_only:
                parts.append(pd.read_parquet(target))
        if args.download_only:
            continue
        frame = pd.concat(parts, ignore_index=True)
        if set(frame.columns) != {"text", "label"} or len(frame) != expected:
            raise ValueError(f"Unexpected schema or row count in {split}")
        if frame.isna().any().any() or not frame["label"].isin(LABELS).all():
            raise ValueError(f"Missing values or invalid labels in {split}")
        if not frame["text"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"Invalid or empty text in {split}")
        frames[split] = frame
        lengths = frame["text"].str.split().str.len()
        summary["splits"][split] = {
            "rows": len(frame),
            "class_counts": {LABELS[int(key)]: int(value) for key, value in frame["label"].value_counts().sort_index().items()},
            "missing_values": int(frame.isna().sum().sum()),
            "duplicate_text_rows": int(frame["text"].duplicated().sum()),
            "word_count": {"min": int(lengths.min()), "median": float(lengths.median()), "p95": float(lengths.quantile(.95)), "max": int(lengths.max())},
        }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.download_only:
        print(f"Downloaded snapshot {revision} to {destination}", flush=True)
        return
    summary["exact_text_overlap_between_train_and_test"] = len(set(frames["train"]["text"]) & set(frames["test"]["text"]))
    combined = pd.concat(frames.values(), ignore_index=True)
    summary["texts_with_conflicting_labels"] = int((combined.groupby("text")["label"].nunique() > 1).sum())
    summary["note"] = "Raw official splits preserved. Duplicate handling and validation splitting are pending. No model evaluation performed."
    report_path = ROOT / "reports/dataset_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
