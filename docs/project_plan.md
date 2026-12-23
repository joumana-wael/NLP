# Project plan

## Deliverables

- Implementation: reusable data pipeline, TF-IDF baseline, LSTM, saved artifacts, prediction interface.
- Testing: leakage checks, preprocessing and inference tests, held-out evaluation and error analysis.
- Documentation: dataset attribution, architecture, experiment settings, measured results, limitations and reproduction instructions.
- Presentation: problem, dataset, methods, comparison, errors, limitations and a working demonstration.

## Planned files

Create these files as their functionality is implemented:

- `requirements.txt`: verified environment dependencies.
- `configs/default.json`: reproducible paths and experiment settings.
- `src/prepare_data.py`: acquisition, inspection and splitting.
- `src/preprocessing.py`: text normalization and vocabulary handling.
- `src/train_baseline.py`: TF-IDF and Logistic Regression pipeline.
- `src/train_lstm.py`: LSTM training and checkpoint selection.
- `src/evaluate.py`: shared evaluation outputs.
- `src/predict.py`: loading artifacts and predicting from raw text.
- `notebooks/exploration.ipynb`: dataset exploration.
- `notebooks/train_colab.ipynb`: run reusable training code in Colab.
- `app.py`: local demonstration interface.

## Experiment rules

Use identical partitions for both models. Select settings using validation data, and keep the test set reserved for final evaluation. Save the seed, vocabulary, label mapping, preprocessing configuration and model together. Report actual measurements, including cases where the baseline performs better.

## Scope

English, single-label classification into four news topics. Performance on customer reviews, unseen topics, or long documents is outside the initial evaluation scope.
