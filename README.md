# Document Analysis: Topic Identification

NLP course project 21: classify English news texts into World, Sports, Business, or Science/Technology using AG News.

## Status

Environment setup, preprocessing, the trained TF-IDF baseline, LSTM sequence preparation, the LSTM model/trainer, and Colab training are complete. The full Colab checkpoint has been imported and verified locally. Final test evaluation and the demo are pending. Local smoke runs test mechanics only.

## Planned approach

- Baseline: TF-IDF with Logistic Regression.
- Main model: word embeddings with an LSTM classifier.
- Evaluation: accuracy, macro precision/recall/F1, per-class results, and a confusion matrix.
- Development: local Python code and tests; a Colab notebook for GPU training if needed.
- Demonstration: local interface using saved model and preprocessing artifacts.

The deep-learning framework is PyTorch. Local development uses a virtual environment; Colab GPU training will be configured in a later step.

## Dataset

Source: [AG News on Hugging Face](https://huggingface.co/datasets/fancyzhx/ag_news).

The published dataset has 120,000 training examples and 7,600 test examples. Its Hugging Face labels are 0 = World, 1 = Sports, 2 = Business, and 3 = Sci/Tech.

Plan: reserve the official test split and take a stratified 10% validation partition from the training split. Audit duplicates and document any changes before finalizing split counts. Fit vocabulary and other learned preprocessing on training data only.

The dataset card describes research/noncommercial use and lists license metadata as unknown. Keep source attribution and acquisition instructions; raw data is excluded from this repository.

## Structure

```text
NLP/
|-- README.md
|-- .gitignore
|-- configs/           # Experiment settings
|-- data/
|   |-- raw/           # Original downloaded data (ignored)
|   `-- processed/     # Prepared datasets and splits (ignored)
|-- notebooks/         # Exploration and Colab training notebooks
|-- src/               # Reusable preprocessing, training and prediction code
|-- tests/             # Data integrity and software tests
|-- models/            # Saved models and tokenizers (ignored)
|-- reports/
|   `-- figures/       # Evaluation tables and plots
|-- docs/              # Project plan and final report material
`-- presentation/      # Slides and demo material
```

Empty directories contain `.gitkeep` files so Git tracks the structure.

## Implementation order

1. Set up the Python environment and record dependencies.
2. Download and inspect AG News; document class counts, lengths and duplicates.
3. Prepare reproducible training/validation/test partitions.
4. Implement and evaluate the baseline on validation data.
5. Implement and train the LSTM; save the best validation checkpoint.
6. Run final test evaluation and error analysis.
7. Build and test the local prediction interface.
8. Complete documentation and presentation.

## Local setup (PowerShell)

Run from the repository root. The local environment uses Python 3.14.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/check_environment.py
.\.venv\Scripts\python.exe src/download_data.py
```

Using the environment's Python directly avoids PowerShell activation-policy issues. In VS Code, select `.venv/Scripts/python.exe` as the Python interpreter or notebook kernel. `ipykernel` is included; a standalone Jupyter server is not installed.

`requirements.txt` pins the direct dependencies. `requirements-lock.txt` records the full Windows environment; it is intended for matching this local setup, not for installing into Colab unchanged.

The downloader saves the original Parquet files under `data/raw/ag_news/`, records the dataset revision, URLs, sizes and SHA-256 checksums in a local manifest, and writes aggregate quality checks to `reports/dataset_summary.json`. It reuses the recorded revision on subsequent runs and verifies existing files. Network access is required to check source metadata even when files are already present. `--download-only` skips the pandas audit and works with Python's standard library.

The raw dataset and virtual environment are ignored by Git. Share the download script and summary report instead. Downloading does not clean, split, or modify the official dataset.

## Preprocessing and partitions

```powershell
.\.venv\Scripts\python.exe src/prepare_data.py
.\.venv\Scripts\python.exe -m pytest -q
```

Cleaning decodes HTML entities, normalizes Unicode to NFC, and collapses whitespace. Case, punctuation, numbers and stop words are preserved. No stemming, vocabulary fitting, tokenization or padding is performed yet. Reuse `clean_text` for inference; fit future vocabulary and TF-IDF statistics on the training partition only.

After cleaning, remove training texts overlapping the official test set, exclude all training rows whose identical cleaned text has conflicting labels, then keep the first copy of each remaining duplicate. Raw files remain unchanged. This removes 4 overlapping rows, 30 conflicting-label rows, and 64 redundant rows. The seeded, stratified 90/10 split yields 107,911 training and 11,991 validation rows. All 7,600 official test rows are retained with their original labels.

Outputs are `data/processed/ag_news/{train,validation,test}.parquet` and `split_assignments.csv`. Each dataset includes `source_id`, `raw_text`, `text`, and `label`. Settings are in `configs/preprocessing.json`; counts are in `reports/preprocessing_summary.json`. No identical cleaned texts cross partitions; near-duplicate detection remains outside this check.

## Baseline training

```powershell
.\.venv\Scripts\python.exe src/train_baseline.py
```

Settings are in `configs/baseline.json`. TF-IDF uses lowercase word unigrams/bigrams, a maximum of 50,000 features, minimum document frequency 2, and sublinear term frequency. Its vocabulary and IDF statistics are fitted only on training data. Logistic Regression compares C values 0.5, 1 and 2 using validation macro F1; all three candidates converged. The selected C=2 model achieved validation accuracy 92.18% and macro F1 92.17%. These are model-selection results, not final test results.

The saved pipeline is `models/baseline/model.joblib`, with label and preprocessing metadata alongside it. Apply `src/preprocessing.py`'s `clean_text` to raw input before calling the pipeline. Only load trusted joblib artifacts. The training script verifies identical predictions after saving and reloading. Full metrics, a majority-class comparison, and experiment timings are in `reports/baseline_validation.json`; the confusion matrix is in `reports/figures/baseline_validation_confusion_matrix.png`. The training script does not load the test partition.

## LSTM vocabulary and sequences

```powershell
.\.venv\Scripts\python.exe src/prepare_sequences.py
.\.venv\Scripts\python.exe -m pytest -q
```

`src/tokenization.py` accepts raw text, applies shared cleaning once, lowercases, and separates words and punctuation while retaining internal apostrophes. Use `tokenize(raw_text)` for new inputs too; do not clean twice. This word tokenizer differs from the baseline's TF-IDF tokenizer by design.

The vocabulary is learned exclusively from training rows. Tokens require at least two training occurrences and are ranked by frequency, with alphabetical tie-breaking. The 30,000-entry limit includes `<PAD>` (0) and `<UNK>` (1). Unseen words map to 1 without changing the vocabulary. The training-token-length 99th percentile is 99; rounding up to a multiple of eight gives a maximum sequence length of 104. Sequences are padded or truncated on the right. 823 training documents (under 1%) are truncated. Settings are in `configs/sequences.json`.

Artifacts:

- `models/lstm/vocabulary.json`: token-to-ID mapping.
- `models/lstm/tokenizer_config.json`: tokenizer settings, special IDs, maximum length, label order and vocabulary checksum.
- `data/processed/ag_news/sequences/{train,validation,test}.npz`: arrays for `input_ids`, effective `lengths`, `labels`, `source_ids`, and vocabulary checksum.
- `reports/sequence_summary.json`: sizes, truncation counts, unknown-token rates and input file checksums.

Load NPZ files with `numpy.load(path, allow_pickle=False)`. IDs are stored as int32 to reduce storage; convert them to `torch.long` before embedding lookup. Labels and effective lengths are int64. Use `padding_idx=0` in the embedding layer and effective lengths for packed LSTM sequences, so padding does not affect the final representation. Preserve source IDs when batching or shuffling. The test partition is only transformed with fixed training-derived settings; no test performance has been measured.

All arrays are verified by reload during preparation. Unit tests cover tokenization, deterministic vocabulary selection, unknown tokens, padding, truncation, and input validation. Generated vocabulary and arrays are ignored by Git; regenerate them using the command above.

## LSTM training and Colab

Architecture: 128-dimensional embeddings (`padding_idx=0`), one unidirectional LSTM with 128 hidden units, dropout 0.3 on the final hidden state, and a four-class linear output. Packed sequences exclude padding from the hidden representation. Cross-entropy receives raw logits; softmax is needed only when displaying prediction probabilities.

Settings are in `configs/lstm.json`: Adam at 0.001, batch size 64, gradient norm clipping at 1.0, at most 15 epochs, and early stopping after three epochs without validation macro F1 improvement. Seeds and deterministic cuDNN settings reduce variation; identical numerical results across hardware/framework versions are not guaranteed. The test sequence file is never loaded by the trainer.

```powershell
# Local functional check: 256 training / 128 validation rows, two small-model epochs.
.\.venv\Scripts\python.exe src/train_lstm.py --smoke --device cpu --output-dir models/lstm/smoke_new
# Full training (auto-select CUDA when available, otherwise CPU).
.\.venv\Scripts\python.exe src/train_lstm.py --output-dir models/lstm/full_run
```

Always choose a new empty output directory; existing runs are protected from overwrite. Outputs include `best.pt`, copied vocabulary/tokenizer metadata, per-epoch `history.json`, and `results.json` with metrics, confusion matrix, configuration and library versions. Checkpoints contain weights and architecture, not serialized model objects. The saved best checkpoint is reloaded and its validation predictions verified. There is no optimizer-state resume support; interrupted runs retain their completed best checkpoint and history, but a new run starts training afresh.

For Colab:

1. Push source files, configs, tests and `notebooks/train_colab.ipynb` to your GitHub repository.
2. Upload/open the notebook in Colab and select a GPU runtime.
3. Run cells in order. The notebook clones the repository and regenerates the data and sequences. An optional commit hash fixes the code revision.
4. Authorize the optional Drive mount to save best checkpoints and history during training.
5. Review validation curves and the confusion matrix, then download the run archive. Store it locally in a new directory under `models/lstm/`.

Use Colab's preinstalled CUDA-enabled PyTorch, not the Windows requirements lock. The notebook records actual runtime dependencies and source commit. Notebook cells are syntax-checked locally; remote GPU execution is not yet verified. Colab GPU availability and runtime duration are limited: see the [Colab FAQ](https://research.google.com/colaboratory/faq.html).

Tests verify padding invariance, unsorted batches, gradient updates, unchanged parameters during evaluation, vocabulary matching, and Windows/Linux newline compatibility. Smoke-run scores are not valid model-comparison results; use full-run validation results for comparison with the baseline, and reserve final test evaluation until model choices are fixed.

## Completed Colab run

The full run selected epoch 4 and stopped after epoch 7. The imported artifacts are in `models/lstm/colab_run_20261223/` (ignored by Git). Full results are in `reports/lstm_validation.json`, with plots under `reports/figures/lstm_*`. Local CPU verification reproduced validation accuracy, macro F1 and the complete confusion matrix; the negligible loss difference is floating-point variation. See `reports/lstm_import_verification.json`.

| Model | Validation accuracy | Validation macro F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 92.18% | 92.17% |
| LSTM (epoch 4) | 91.59% | 91.58% |

The baseline leads by 0.59 percentage points in accuracy on this validation split. The LSTM training loss continues decreasing after epoch 4 while validation loss rises, indicating overfitting. Its largest confusion is Business predicted as Sci/Tech (268 examples). These are validation results used for model selection, not final held-out test results.

To recheck the imported model:

```powershell
.\.venv\Scripts\python.exe src/verify_lstm_run.py models/lstm/colab_run_20261223
```

